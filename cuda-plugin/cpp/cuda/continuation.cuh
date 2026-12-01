// Optional two-batch continuation. Included inside namespace qe.
// Complete anchors provide both predictions; predicted traces never seed others.
using md::P_ANCHOR; using md::P_ACCEPTED; using md::P_FALLBACK; using md::P_BYPASSED;
using md::P_AUDIT; using md::P_AUDIT_FAILED; using md::P_SOURCE_UNCERTAIN;
using md::P_ROOT_COUNT; using md::CONTINUATION_APPROXIMATE;

__global__ void continuation_plan(Device st,int nf,int stride){
  if(blockIdx.x||threadIdx.x)return;
  int left=0;st.anchor_left[0]=st.anchor_right[0]=0;
  while(left<nf-1){
    const int right=md::continuation_next_anchor(st.period,nf,left,stride);
    for(int f=left+1;f<right;++f){st.anchor_left[f]=left;st.anchor_right[f]=right;}
    st.anchor_left[right]=st.anchor_right[right]=right;left=right;
  }
}

__global__ void continuation_hold(Device st,int traces,int nf,bool enabled){
  const int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=traces)return;
  if(!enabled){st.prediction_flags[t]=P_BYPASSED;}
  else if(st.anchor_left[t%nf]==st.anchor_right[t%nf]){
    st.prediction_flags[t]=P_ANCHOR;atomicAdd(&st.stats[CONT_ANCHORS],1ULL);
  }else{st.prediction_flags[t]=0;st.active[t]=0;}
  if(st.active[t])st.queue[atomicAdd(st.queue_n,1)]=t;
}

__device__ bool group_close(Device st,int t,int j,int K,double root){
  const size_t p=static_cast<size_t>(t)*K;
  return (j&&root-st.roots[p+j-1]<=st.close_root_rtol*fabs(root))||
         (j+1<st.count[t]&&st.roots[p+j+1]-root<=st.close_root_rtol*fabs(st.roots[p+j+1]));
}

__device__ md::GroupResult root_group(Device st,int t,int j,int L,int nf,int K,double rtol){
  const size_t p=static_cast<size_t>(t)*K;const int model=t/nf;
  const double root=st.roots[p+j];
  if(group_close(st,t,j,K,root)){
    md::GroupResult result;result.flags=md::GROUP_CLOSE_ROOT;return result;
  }
  const double lo=j?.5*(st.roots[p+j-1]+root):st.bounds[2*model];
  const double hi=j+1<st.count[t]?.5*(root+st.roots[p+j+1]):st.bounds[2*model+1];
  return md::group_velocity(medium(st,model,L),md::two_pi<double>()/st.trace_period(t,nf),root,lo,hi,rtol,st.close_root_rtol);
}

// verify is only used by the independent high-accuracy path. In this
// balanced/fast stage it holds one immutable eligibility bit per anchor.
__global__ void continuation_sources(Device st,int traces,int K){
  const int t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t<traces)st.verify[t]=st.prediction_flags[t]==P_ANCHOR&&
      md::continuation_source_safe(st.roots+static_cast<size_t>(t)*K,st.count[t],K,st.flags[t],st.close_root_rtol);
}

#if MD_COOPERATIVE_ANCHORS
// Each quartet evaluates the four independent coordinates of one Richardson
// stencil. All roots of an anchor share coefficients for the central frequency
// and the first three pairs of frequency offsets. Later halvings use the
// uncached evaluator for their own frequency.
struct AnchorStencil {
  md::Medium model;
  const double *table;
  unsigned mask;
  int lane;
  double polished;

  __device__ md::Medium at_frequency(int column) const {
    auto m=model;
    if(table && column<7){
      m.ka=table+size_t(column)*3*m.L;
      m.kb=m.ka+m.L;m.gammk=m.kb+m.L;
    }
    return m;
  }

  __device__ double polish(double,double,double,double,int &) const {return polished;}

  __device__ md::GroupSamples sample(double omega,double c,double hc,double hw,
                                    int depth,int &evaluations) const {
    const double step=lane<2?hc:hw;
    const double factor=MD_EXP(lane%2?-step:step);
    const bool fixed=lane<2;
    const auto m=at_frequency(fixed?0:1+2*depth+(lane-2));
    const double value=md::shape_evaluate(m,fixed?omega:omega*factor,fixed?c*factor:c).g;
    evaluations+=4;
    return {__shfl_sync(mask,value,0,4),__shfl_sync(mask,value,1,4),
            __shfl_sync(mask,value,2,4),__shfl_sync(mask,value,3,4)};
  }
};

__global__ void compact_anchor_roots(Device st,int L,int nf,int K){
  const int t=blockIdx.x;
  if(st.prediction_flags[t]!=P_ANCHOR)return;
  const int f=t%nf,model=t/nf,m=t-f;
  const int left=f?st.anchor_left[f-1]:f;
  const int right=f+1<nf?st.anchor_right[f+1]:f;
  const int nr=st.count[t];
  const size_t start=size_t(t)*K;
  const bool needed=st.verify[t]&&((left<f-1&&st.verify[m+left]&&st.count[m+left]==nr)||
                                  (right>f+1&&st.verify[m+right]&&st.count[m+right]==nr));
  if(!needed){
    for(int j=threadIdx.x;j<K;j+=blockDim.x)st.slopes[start+j]=CUDART_NAN;
    if(!threadIdx.x&&nr>0)
      atomicAdd(&st.stats[CONT_PRESCREEN_SKIPPED_ROOTS],static_cast<unsigned long long>(nr));
    return;
  }
  if(!threadIdx.x){
    atomicAdd(&st.stats[CONT_DERIVATIVE_ROOTS],static_cast<unsigned long long>(nr));
    st.next_queue[atomicAdd(st.next_n,1)]=t;
  }
  if(!MD_TRACE_CONSTANTS)return;
  auto base=medium(st,model,L);
  const double omega=md::two_pi<double>()/st.trace_period(t,nf);
  double *ka=st.continuation_constants+size_t(t)*3*L;
  for(int j=threadIdx.x;j<L;j+=blockDim.x)
    prepare_trace_layer<false>(j,L,omega,base.vp[j],base.vs[j],ka,ka+L,ka+2*L);
}

__global__ void polish_anchor_roots(Device st,int nf,int L,int K){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  const int trace=i/K,j=i%K;
  if(trace>=*st.next_n)return;
  const int t=st.next_queue[trace],model=t/nf,nr=st.count[t];
  if(j>=nr)return;
  auto m=medium(st,model,L);
  if(MD_TRACE_CONSTANTS){
    m.ka=st.continuation_constants+size_t(t)*3*L;m.kb=m.ka+L;m.gammk=m.kb+L;
  }
  m.refinement=1;
  const double omega=md::two_pi<double>()/st.trace_period(t,nf);
  const size_t p=size_t(t)*K;const double root=st.roots[p+j];
  const double lo=j?.5*(st.roots[p+j-1]+root):st.bounds[2*model];
  const double hi=j+1<nr?.5*(st.roots[p+j+1]+root):st.bounds[2*model+1];
  int ev=0;
  // Active balanced/fast anchors have finished independent search. Their
  // temporary full-root buffers can now hold the private polished center.
  st.full_roots[p+j]=(root>lo&&root<hi)?md::group_polish(m,omega,root,lo,hi,ev):CUDART_NAN;
  atomicAdd(&st.stats[CONT_EVALS],static_cast<unsigned long long>(ev));
  atomicAdd(&st.stats[CONT_DERIVATIVE_EVALS],static_cast<unsigned long long>(ev));
}

__global__ void anchor_slopes(Device st,int L,int nf,int K,double rtol){
  const int index=blockIdx.x;if(index>=*st.next_n)return;
  const int t=st.next_queue[index],model=t/nf,f=t%nf,nr=st.count[t];const size_t start=size_t(t)*K;
  const double omega=md::two_pi<double>()/st.trace_period(t,nf);
  auto base=medium(st,model,L);base.refinement=1;
  extern __shared__ double coefficients[];
  if(MD_TRACE_CONSTANTS){
    for(int n=threadIdx.x;n<7*L;n+=blockDim.x){
      const int column=n/L,layer=n%L;
      double *ka=coefficients+size_t(column)*3*L;
      if(!column){
        const double *central=st.continuation_constants+size_t(t)*3*L;
        for(int i=layer;i<3*L;i+=L)ka[i]=central[i];
      }else{
        const double hw=ldexp(.001,-((column-1)/2));
        const double w=omega*MD_EXP(column%2?hw:-hw);
        prepare_trace_layer<false>(layer,L,w,base.vp[layer],base.vs[layer],ka,ka+L,ka+2*L);
      }
    }
    __syncthreads();
  }
  const int lane=threadIdx.x%4;
  AnchorStencil stencil{base,MD_TRACE_CONSTANTS?coefficients:nullptr,0xfu<<(threadIdx.x&28),lane,0.};
  const double *roots=st.roots+start;
  for(int j=threadIdx.x/4;j<nr;j+=blockDim.x/4){
    const double root=roots[j];
    const double lo=j?.5*(roots[j-1]+root):st.bounds[2*model];
    const double hi=j+1<nr?.5*(root+roots[j+1]):st.bounds[2*model+1];
    stencil.polished=st.full_roots[start+j];
    const auto g=md::group_from_stencil(stencil,omega,root,lo,hi,rtol);
    if(!lane){
      atomicAdd(&st.stats[CONT_EVALS],static_cast<unsigned long long>(g.evaluations));
      atomicAdd(&st.stats[CONT_DERIVATIVE_EVALS],static_cast<unsigned long long>(g.evaluations));
      st.slopes[start+j]=isfinite(g.slope)&&!g.flags?g.slope:CUDART_INF;
      if(st.group_output&&j<K-2){
        const size_t out=(size_t(model)*(K-2)+j)*nf+f;
        st.group_output[out]=g.flags?CUDART_NAN:g.velocity;st.group_flags[out]=g.flags;
      }
    }
  }
  for(int j=nr+threadIdx.x;j<K;j+=blockDim.x)st.slopes[start+j]=CUDART_NAN;
}

#else
__global__ void serial_anchor_slopes(Device st,int traces,int L,int nf,int K,double rtol){
  const int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=traces*K)return;
  st.slopes[index]=CUDART_NAN;
  const int t=index/K,j=index%K;
  if(st.prediction_flags[t]!=P_ANCHOR||j>=st.count[t])return;
  const int f=t%nf,m=t-f;
  const int left=f?st.anchor_left[f-1]:f;
  const int right=f+1<nf?st.anchor_right[f+1]:f;
  const bool needed=(left<f-1&&st.verify[m+left]&&st.count[m+left]==st.count[t])||
                    (right>f+1&&st.verify[m+right]&&st.count[m+right]==st.count[t]);
  if(!st.verify[t]||!needed){
    if(j==0)atomicAdd(&st.stats[CONT_PRESCREEN_SKIPPED_ROOTS],static_cast<unsigned long long>(st.count[t]));
    return;
  }
  if(j==0)atomicAdd(&st.stats[CONT_DERIVATIVE_ROOTS],static_cast<unsigned long long>(st.count[t]));
  const auto result=root_group(st,t,j,L,nf,K,rtol);
  atomicAdd(&st.stats[CONT_EVALS],static_cast<unsigned long long>(result.evaluations));
  atomicAdd(&st.stats[CONT_DERIVATIVE_EVALS],static_cast<unsigned long long>(result.evaluations));
  if(!result.flags&&isfinite(result.slope)){
    st.slopes[index]=result.slope;
    if(st.group_output&&j<K-2){
      const size_t out=(static_cast<size_t>(t/nf)*(K-2)+j)*nf+t%nf;
      st.group_output[out]=result.velocity;st.group_flags[out]=0;
    }
  }
}

#endif

__device__ void continuation_fallback(Device st,int t,int K){
  const size_t p=static_cast<size_t>(t)*K;
  st.prediction_flags[t]|=P_FALLBACK;st.active[t]=1;st.count[t]=0;st.prev_count[t]=-1;st.status[t]=0;st.level[t]=-1;st.flags[t]=0;
  st.cache_n[t]=0;st.verify[t]=0;st.guard_count[t]=-1;st.full_count[t]=-1;
  for(int j=0;j<K;++j){st.previous[p+j]=CUDART_NAN;st.roots[p+j]=CUDART_NAN;}
  st.queue[atomicAdd(st.queue_n,1)]=t;atomicAdd(&st.stats[CONT_FALLBACKS],1ULL);
}

// Reject cheap geometry failures before running any secular functions. Pack
// only eligible traces so neighboring lanes do useful correction work rather
// than waiting for a small scattered subset of an otherwise inactive warp.
__global__ void continuation_prepare(Device st,int traces,int nf,int K,double tol){
  const int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=traces)return;
  // Observation fallback leaves completed traces active in the legacy path.
  // Hold every completed anchor before a second round can inspect activity.
  if(st.prediction_flags[t]==P_ANCHOR){st.active[t]=0;return;}
  if(st.level[t]==-3||st.level[t]==-4){st.prediction_flags[t]=P_BYPASSED;return;}
  const int f=t%nf,model=t/nf,left=model*nf+st.anchor_left[f],right=model*nf+st.anchor_right[f];
  if((st.flags[left]|st.flags[right])&4096u)st.prediction_flags[t]|=P_SOURCE_UNCERTAIN;
  const size_t p=static_cast<size_t>(t)*K,pl=static_cast<size_t>(left)*K,pr=static_cast<size_t>(right)*K;
  const double dl=md::continuation_log_step(st.period[f],st.period[left%nf]);
  const double dr=md::continuation_log_step(st.period[f],st.period[right%nf]);
  const double lower=st.bounds[2*model],upper=st.bounds[2*model+1];
  const int nr=st.count[left];
  unsigned reason=P_ROOT_COUNT;
  if(nr>0&&nr<=K&&st.count[right]==nr&&upper>lower){
    reason=md::continuation_predict(st.roots+pl,st.roots+pr,st.slopes+pl,st.slopes+pr,nr,
                                    dl,dr,lower,upper,tol,st.previous+p,st.full_roots+p);
  }
  if(!reason){
    st.count[t]=nr;
    st.next_queue[atomicAdd(st.next_n,1)]=t;
    atomicAdd(&st.stats[CONT_CANDIDATES],1ULL);
  }else{st.prediction_flags[t]|=reason;continuation_fallback(st,t,K);}
}

// Match the existing global search's prepared evaluator. These constants
// depend on frequency but not on the local root's velocity. Derivative
// stencils deliberately do not reuse them when perturbing frequency.
template<bool FP32>
__global__ void continuation_constants(Device st,int L,int nf){
  for(int index=blockIdx.x;index<*st.next_n;index+=gridDim.x){
    const int t=st.next_queue[index],model=t/nf;
    const double omega=md::two_pi<double>()/st.trace_period(t,nf);
    double *ka=st.continuation_constants+static_cast<size_t>(t)*3*L;
    for(int j=threadIdx.x;j<L;j+=blockDim.x)
      prepare_trace_layer<FP32>(j,L,omega,st.a[static_cast<size_t>(model)*L+j],
                               st.b[static_cast<size_t>(model)*L+j],ka,ka+L,ka+2*L);
  }
}

// A successful independent root window is immutable for both the audit and
// the FP32 confirmation. Stages pass just its status through the existing
// per-trace search scratch; prediction and fallback use disjoint traces.
#include "cuda/continuation_audit.cuh"

// Every lane reaches the collectives, including lanes past the last root.
__device__ unsigned first_continuation_issue(unsigned issue,unsigned mask,int width){
  const unsigned failed=(__ballot_sync(mask,issue!=0)&mask);
  if(!failed)return 0;
  return __shfl_sync(mask,issue,(__ffs(failed)-1)%width,width);
}

// FP32 can lose several ppm in a Rayleigh recurrence while preserving the
// signed crossing. Check its reported float in a two-ULP neighborhood using
// the original double model; only a failed narrow check needs refinement.
template<bool reduce_polishes>
__device__ unsigned confirm_float_rayleigh_root(const md::Medium &m,double omega,double lo,double hi,
    double tol,double accept,double &root,unsigned long long &evals,unsigned &polished,
    unsigned long long *immediate_counter){
  const unsigned rejected=md::P_CORRECTION|md::P_REVIEW;
  const double reported=static_cast<float>(root);
  const double span=fmax(.5*FLT_EPSILON,fmin(.125*tol,2.*FLT_EPSILON))*reported;
  const double a=fmax(lo,reported-span),b=fmin(hi,reported+span);
  const double fa=md::evaluate(m,omega,a),fb=md::evaluate(m,omega,b);
  evals+=2;
  if(!isfinite(fa)||!isfinite(fb))return rejected;
  if(a<b&&(fa==0.||fb==0.||((fa<0.)!=(fb<0.))))return 0;
  const double flo=md::evaluate(m,omega,lo),fhi=md::evaluate(m,omega,hi);
  evals+=2;
  if(!isfinite(flo)||!isfinite(fhi)||((flo<0.)==(fhi<0.)&&flo!=0.&&fhi!=0.))return rejected;
  const double max_shift=4.*fmax(tol,8.*FLT_EPSILON)*reported;
  const double refine_tol=fmin(tol,1e-9);
  if constexpr (MD_LOCAL_FP64_POLISH){
    // The narrow endpoints agree in sign. Exactly one full-window endpoint
    // has the opposite sign. Expand toward it, within the existing maximum
    // admissible displacement. A clipped endpoint can reuse its full sample.
    // Keep the original solve for residual-gated and endpoint-zero cases.
    if(accept>=1.&&a<b&&lo<reported&&reported<hi&&flo!=0.&&fhi!=0.){
      const bool left=(flo<0.)!=(fa<0.);
      const double inner=left?a:b,fi=left?fa:fb;
      const double outer=left?fmax(lo,reported-max_shift):fmin(hi,reported+max_shift);
      if(left?outer<inner:outer>inner){
        double fo;
        if(outer==lo)fo=flo;
        else if(outer==hi)fo=fhi;
        else{fo=md::evaluate(m,omega,outer);++evals;}
        if(isfinite(fo)&&(fo==0.||((fo<0.)!=(fi<0.)))){
          int calls=0;
          const double local=md::refine_root(m,omega,left?outer:inner,left?inner:outer,
                                             left?fo:fi,left?fi:fo,refine_tol,calls);
          evals+=calls;
          // Near a float midpoint the two valid FP64 brackets can round to
          // adjacent output floats. Keep the original full refinement there.
          const double margin=fmax(md::coordinate_floor(m),refine_tol)*fmax(fabs(lo),fabs(hi));
          if(isfinite(local)&&local>=fmin(inner,outer)&&local<=fmax(inner,outer)&&
             fabs(local-reported)+margin<max_shift&&
             static_cast<float>(local-margin)==static_cast<float>(local+margin)){
            root=local;++polished;
            // At most 258 roots per trace. Pack both counts so the existing
            // integer shuffle reduction sums them without carry between fields.
            if constexpr (reduce_polishes)polished+=1u<<16;else atomicAdd(immediate_counter,1ULL);
            return 0;
          }
        }
      }
    }
  }
  int calls=0;
  const double corrected=md::refine_root(m,omega,lo,hi,flo,fhi,refine_tol,calls);
  evals+=calls;
  if(!isfinite(corrected)||corrected<lo||corrected>hi||fabs(corrected-reported)>max_shift)return rejected;
  if(accept<1.){
    const double f=md::evaluate(m,omega,corrected);++evals;
    if(!isfinite(f)||fabs(f)>accept)return rejected;
  }
  root=corrected;++polished;
  return 0;
}

enum class CorrectionStage { complete, windows, serial_gaps, finish };

template<bool FP32, CorrectionStage stage=CorrectionStage::complete,bool save_windows=false,bool reduce_polishes=false>
__global__ void continuation_correct(Device st,int traces,int L,int nf,int K,int modes,double tol,
                                     double accept,int subwarp_min_traces){
  // A 128-thread block holds sixteen low-order traces at width eight. Keep
  // a full warp on short queues until at least one such block can fill each SM.
  const int candidates=*st.next_n;
  const int width=K<=8&&candidates>=subwarp_min_traces?8:32;
  const int warp_lane=threadIdx.x%32;
  const unsigned mask=width==8?(0xffu<<(warp_lane&24)):0xffffffffu;
  const int lane=warp_lane%width;
  const int index=blockIdx.x*(blockDim.x/width)+threadIdx.x/width;
  if(index>=traces||index>=candidates)return;
  if((stage==CorrectionStage::complete||stage==CorrectionStage::windows) && index==0&&lane==0&&width==8)
    atomicAdd(&st.stats[CONT_SUBWARP_TRACES],static_cast<unsigned long long>(candidates));
  const int t=st.next_queue[index],f=t%nf,model=t/nf;
  const int nr=st.count[t];
  const size_t p=static_cast<size_t>(t)*K;
  const double omega=md::two_pi<double>()/st.period[f];
  const double dl=md::continuation_log_step(st.period[f],st.period[st.anchor_left[f]]);
  const double dr=md::continuation_log_step(st.period[f],st.period[st.anchor_right[f]]);
  const double lower=st.bounds[2*model],upper=st.bounds[2*model+1];
  auto base=medium(st,model,L);
  if(st.continuation_constants){
    base.ka=st.continuation_constants+static_cast<size_t>(t)*3*L;
    base.kb=base.ka+L;base.gammk=base.ka+2*L;
  }
  const auto med=secular_medium<FP32>(st,base,static_cast<size_t>(model)*L);
  unsigned long long evals=0;
  unsigned issue=0, examined=0;
  if constexpr (stage==CorrectionStage::finish||stage==CorrectionStage::serial_gaps) {
    issue=st.status[t];
  } else {
    double first_phase=0.;
    if(med.wave&&lane==0){first_phase=md::love_phase(med,omega,lower);++evals;}
    first_phase=__shfl_sync(mask,first_phase,0,width);
    issue=isfinite(first_phase)?0u:md::P_AUDIT_FAILED;
    const double first_level=floor(first_phase/(md::two_pi<double>()*.5));
    const double root_tol=md::continuation_root_tol(med,tol,st.love_phase);
    // Roots and their overlap checks are consumed in ascending rank. For grids
    // requesting more roots than lanes, the previous tile is already visible.
    for(int first=0;first<nr&&!issue;first+=width){
      const int j=first+lane;
      unsigned local=0;
      if(j<nr){
        const double disagreement=st.full_roots[p+j];
        md::ContinuationEdges edges;
        const bool save_edges=stage==CorrectionStage::windows&&save_windows;
        local=md::continuation_root(med,omega,dl,dr,lower,upper,st.previous+p,disagreement,j,nr,
                                    tol,root_tol,accept,first_level,st.full_roots[p+j],
                                    st.lo[p+j],st.hi[p+j],evals,save_edges&&med.wave?&edges:nullptr);
        if(save_edges&&!local){
          // A compiled Dunkin value-and-shape evaluation can differ in its last
          // bits from the scalar evaluator. Preserve the original signed values
          // used by refinement. Only SH currently shares its single recurrence.
          if(!med.wave){
            edges.lower=md::shape_evaluate(med,omega,st.lo[p+j]);
            edges.upper=md::shape_evaluate(med,omega,st.hi[p+j]);evals+=2;
          }
          // Target slots are private until commit. These four bracket/witness
          // arrays are overwritten before any later independent search reads them.
          st.flo[p+j]=edges.lower.f;st.fhi[p+j]=edges.upper.f;
          st.roots[p+j]=edges.lower.g;st.guard_roots[p+j]=edges.upper.g;
        }
        // P_BRACKET exits before refine_root. Other results have attempted it.
        if(st.profile&&local!=md::P_BRACKET)++examined;
      }
      __syncwarp(mask);
      if(j>0&&j<nr&&isfinite(st.full_roots[p+j])&&md::continuation_close<std::decay_t<decltype(med)>>(
            st.full_roots[p+j-1],st.full_roots[p+j],st.close_root_rtol))local=md::P_CORRECTION|md::P_REVIEW;
      issue=first_continuation_issue(local,mask,width);
    }
    if constexpr (stage==CorrectionStage::windows) {
      if(st.profile){
        for(int d=width/2;d;d/=2)examined+=__shfl_down_sync(mask,examined,d,width);
        if(!lane)atomicAdd(&st.stats[CONT_WINDOW_REFINEMENTS],static_cast<unsigned long long>(examined));
      }
      for(int d=width/2;d;d/=2)evals+=__shfl_down_sync(mask,evals,d,width);
      if(!lane){
        st.status[t]=static_cast<int>(issue);
        if(st.profile)atomicAdd(&st.stats[CONT_WINDOW_EVALS],evals);
        atomicAdd(&st.stats[CONT_EVALS],evals);
      }
      return;
    }
  }
  bool audited=!issue||(issue&md::P_AUDIT_FAILED);
  if constexpr (stage==CorrectionStage::complete||stage==CorrectionStage::serial_gaps) {
    const size_t tab=static_cast<size_t>(model)*TABLE;
    if(!issue){
      const double limit=nr==K?st.hi[p+nr-1]:upper;
      const double nlo=__shfl_sync(mask,lane==0?md::density_base(med,lower):0.,0,width);
      const double nhi=__shfl_sync(mask,lane==0?md::density_base(med,limit):0.,0,width);
      const int gaps=nr+(nr<K);
      for(int first=0;first<gaps&&!issue;first+=width){
        const int gap=first+lane;
        unsigned local=0;
        if(st.profile&&gap<gaps){
          const double a=gap?st.hi[p+gap-1]:lower,b=gap<nr?st.lo[p+gap]:upper;
          if(b>a)++examined;
        }
        if(gap<gaps)local=md::continuation_gap(med,omega,lower,limit,st.lo+p,st.hi+p,nr,gap,
                               st.tx+tab,st.tn+tab,st.nt[model],st.seeds+2*model,nlo,nhi,nullptr,-1,evals);
        issue=first_continuation_issue(local,mask,width);
      }
    }
  }
  if constexpr (stage==CorrectionStage::serial_gaps){
    for(int d=width/2;d;d/=2)examined+=__shfl_down_sync(mask,examined,d,width);
    if(!lane)atomicAdd(&st.stats[CONT_GAPS],static_cast<unsigned long long>(examined));
    for(int d=width/2;d;d/=2)evals+=__shfl_down_sync(mask,evals,d,width);
    if(!lane){
      st.status[t]=static_cast<int>(issue);
      atomicAdd(&st.stats[CONT_GAP_EVALS],evals);
      atomicAdd(&st.stats[CONT_EVALS],evals);
    }
    return;
  }
  unsigned polished=0,checked=0;
  if constexpr (FP32){
    if(!issue&&!med.wave){
      // The prepared constants attached to 'base' contain packed floats.
      // Obtain the original FP64 medium for this independent local check.
      // The split audit has finished reading the FP32 coefficients. With the
      // default acceptance test this buffer now holds original-model FP64
      // coefficients for the same omega, including half-space terms.
      const bool prepared=MD_COOPERATIVE_AUDIT&&K<=32&&stage==CorrectionStage::finish && st.continuation_constants && accept>=1.;
      const auto original=prepared?base:medium(st,model,L);
      for(int first=0;first<nr&&!issue;first+=width){
        const int j=first+lane;
        unsigned local=0;
        if(j<nr){
          ++checked;
          local=confirm_float_rayleigh_root<reduce_polishes>(original,omega,st.lo[p+j],st.hi[p+j],tol,accept,
                                            st.full_roots[p+j],evals,polished,
                                            &st.stats[CONT_LOCAL_FP64_POLISHED]);
          if(!local&&accept<1.){
            const double f=md::evaluate(med,omega,st.full_roots[p+j]);++evals;++examined;
            if(!isfinite(f)||fabs(f)>accept)local=md::P_CORRECTION|md::P_REVIEW;
          }
        }
        __syncwarp(mask);
        if(j>0&&j<nr&&md::continuation_close<std::decay_t<decltype(med)>>(
             st.full_roots[p+j-1],st.full_roots[p+j],st.close_root_rtol))
          local=md::P_CORRECTION|md::P_REVIEW;
        issue=first_continuation_issue(local,mask,width);
      }
      for(int offset=width/2;offset>0;offset/=2){
        checked+=__shfl_down_sync(mask,checked,offset,width);
        polished+=__shfl_down_sync(mask,polished,offset,width);
      }
      if(lane==0){
        if constexpr (reduce_polishes){if(polished>>16)atomicAdd(&st.stats[CONT_LOCAL_FP64_POLISHED],static_cast<unsigned long long>(polished>>16));}
        atomicAdd(&st.stats[CONT_FP64_CHECKED],static_cast<unsigned long long>(checked));
        atomicAdd(&st.stats[CONT_FP64_POLISHED],static_cast<unsigned long long>(reduce_polishes?polished&0xffffu:polished));
      }
    }
  }
  if constexpr (stage==CorrectionStage::finish){
    if(FP32&&st.profile&&accept<1.){
      for(int d=width/2;d;d/=2)examined+=__shfl_down_sync(mask,examined,d,width);
      if(!lane)atomicAdd(&st.stats[CONT_CONFIRM_ACCEPT_EVALS],static_cast<unsigned long long>(examined));
    }
  }
  for(int offset=width/2;offset>0;offset/=2)evals+=__shfl_down_sync(mask,evals,offset,width);
  if(lane!=0)return;
  if(stage==CorrectionStage::finish&&st.profile)atomicAdd(&st.stats[CONT_CONFIRM_EVALS],evals-examined);
  st.prediction_flags[t]|=issue|(audited?P_AUDIT:0u);
  if(issue&P_AUDIT_FAILED)atomicAdd(&st.stats[CONT_AUDIT_FAILED],1ULL);
  atomicAdd(&st.stats[CONT_EVALS],evals);
  if(!issue){
    if(polished){st.flags[t]|=FP64_REPAIR;atomicAdd(&st.stats[FP64_REPAIRS],1ULL);}
    for(int j=0;j<K;++j)st.roots[p+j]=j<nr?st.full_roots[p+j]:CUDART_NAN;
    st.count[t]=nr;st.level[t]=12;st.active[t]=0;st.flags[t]|=CONTINUATION_APPROXIMATE|2048u;
    st.prediction_flags[t]|=P_ACCEPTED;
    for(int j=0;j<modes;++j){
      const double root=j<nr?st.roots[p+j]:CUDART_NAN;
      st.output[(static_cast<size_t>(model)*modes+j)*nf+f]=root;
      if(root>=.99*med.vs[L-1])st.flags[t]|=CUTOFF;
    }
    atomicAdd(&st.stats[CONT_ACCEPTED],1ULL);
  }else{
    // Restore a clean trace before the unchanged complete search fallback.
    continuation_fallback(st,t,K);
  }
}

__global__ void group_output(Device st,int traces,int L,int nf,int K,int modes,double rtol){
  const int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=traces*modes)return;
  const int t=index/modes,j=index%modes,model=t/nf;
  const size_t out=(static_cast<size_t>(model)*modes+j)*nf+t%nf;
  if(st.prediction_flags&&st.prediction_flags[t]==P_ANCHOR&&
     !isnan(st.slopes[static_cast<size_t>(t)*K+j])){
    // A failed derivative and its diagnostic can also be reused. +inf is the
    // private marker for an evaluated slope that cannot support prediction.
    if(st.group_flags[out])atomicAdd(&st.stats[GROUP_INVALID],1ULL);
    atomicAdd(&st.stats[GROUP_REUSED],1ULL);return;
  }
  st.group_output[out]=CUDART_NAN;st.group_flags[out]=1u;
  if(j>=st.count[t]||!isfinite(st.output[out])){atomicAdd(&st.stats[GROUP_INVALID],1ULL);return;}
  const auto result=root_group(st,t,j,L,nf,K,rtol);
  st.group_flags[out]=result.flags;st.group_output[out]=result.flags?CUDART_NAN:result.velocity;
  atomicAdd(&st.stats[GROUP_EVALS],static_cast<unsigned long long>(result.evaluations));
  if(result.flags)atomicAdd(&st.stats[GROUP_INVALID],1ULL);
}
