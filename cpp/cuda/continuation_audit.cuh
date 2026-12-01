// Cooperative CUDA verification of exactly the scalar continuation_gap probes.
// One block handles one compact candidate. Report the first failed gap and
// probe in the scalar ordering regardless of device execution order.
// The secondary global search can only read cache entries below cache_n.
// Every fallback resets cache_n to zero. Completed anchors do not re-enter
// search, so the two cache arrays can temporarily store per-model knots here.
// Continuation requires nf>=8, hence nf*CACHE >= 2048 >= 6*L per model.
__global__ void continuation_sort_probes(Device st,int L,int nf,int K){
  const int model=blockIdx.x, n=6*L, width=sort_width(n);
  extern __shared__ double data[];
  double *x=data,*ordinal=x+width;
  const size_t layer=static_cast<size_t>(model)*L;
  for(int i=threadIdx.x;i<width;i+=blockDim.x){
    double c=CUDART_INF;
    if(i<n){
      const double v=i%6<3?st.a[layer+i/6]:st.b[layer+i/6];
      c=v*(1.+(i%3-1)*1e-7);
    }
    x[i]=c;ordinal[i]=i;
  }
  __syncthreads();
  sort_pairs(x,ordinal,n);
  const size_t offset=static_cast<size_t>(model)*nf*CACHE;
  for(int i=threadIdx.x;i<n;i+=blockDim.x){
    st.cache_x[offset+i]=x[i];
    st.cache_y[offset+i]=ordinal[i];
  }
  if(st.reuse_density){
    // Reuse the spare tail of the per-model cache (6*L+32 <= nf*CACHE).
    // Candidate counts were finalized by continuation_prepare on this stream.
    int uses=0;
    for(int f=threadIdx.x;f<nf;f+=blockDim.x){
      const int t=model*nf+f;
      const unsigned flags=st.prediction_flags[t];
      if(!(flags&(md::P_ANCHOR|md::P_BYPASSED|md::P_FALLBACK))&&st.count[t]>0&&st.count[t]<K)++uses;
    }
    __shared__ int multiple;
    if(!threadIdx.x)multiple=0;
    __syncthreads();
    if(uses)atomicAdd(&multiple,uses);
    __syncthreads();
    double *coords=st.cache_x+offset+n;
    if(!threadIdx.x)coords[31]=multiple>=2;
    if(multiple>=2&&threadIdx.x<31){
      const auto m=medium(st,model,L);
      const double lo=st.bounds[2*model],hi=st.bounds[2*model+1];
      const double nlo=md::density_base(m,lo),nhi=md::density_base(m,hi);
      const int q=threadIdx.x+1;
      const size_t tab=static_cast<size_t>(model)*TABLE;
      if(st.profile&&!threadIdx.x&&nhi>nlo)atomicAdd(&st.stats[CONT_DENSITY_INVERSIONS],31ULL);
      if(nhi>nlo)coords[q-1]=md::inverse_density(m,st.tx+tab,st.tn+tab,st.nt[model],nlo+(nhi-nlo)*q/32.);
    }
  }
}

__device__ int continuation_probe_bound(const double *x,int n,double c,bool after_equal){
  int lo=0,hi=n;
  while(lo<hi){
    const int mid=(lo+hi)/2;
    if(x[mid]<c||(after_equal&&x[mid]==c))lo=mid+1;
    else hi=mid;
  }
  return lo;
}

template<bool FP32>
__global__ void continuation_audit(Device st,int L,int nf,int K){
  const int index=blockIdx.x;
  if(index>=*st.next_n)return;
  const int t=st.next_queue[index];
  if(st.status[t])return; // A window already supplied the rejection reason.
  const int lane=threadIdx.x, nr=st.count[t], gaps=nr+(nr<K), model=t/nf;
  const size_t offset=static_cast<size_t>(t)*K;
  const double omega=md::two_pi<double>()/st.period[t%nf];
  const double lower=st.bounds[2*model],upper=st.bounds[2*model+1];
  const double limit=nr==K?st.hi[offset+nr-1]:upper;
  auto base=medium(st,model,L);
  if(st.continuation_constants){
    base.ka=st.continuation_constants+static_cast<size_t>(t)*3*L;
    base.kb=base.ka+L;base.gammk=base.kb+L;
  }
  const auto med=secular_medium<FP32>(st,base,static_cast<size_t>(model)*L);
  // Launch is restricted to K <= 32. One slot per actual gap, including
  // the upper tail when the anchor prefix is shorter than the root capacity.
  __shared__ double a[32],b[32],sign[32],minimum[32],density_a[32],density_b[32];
  __shared__ md::ShapeSample ends[64];
  __shared__ double nlo,nhi;
  __shared__ unsigned first;
  __shared__ int probe_start[32],probe_count[32],prefix[33];
  const size_t probe_offset=static_cast<size_t>(model)*nf*CACHE;
  const double *speeds=st.cache_x+probe_offset,*ordinals=st.cache_y+probe_offset;
  unsigned long long evals=0,edges_reused=0,coord_hits=0,inversions=0;
  if(!lane){first=UINT_MAX;nlo=md::density_base(med,lower);}
  if(lane==1)nhi=md::density_base(med,limit);
  if(lane<gaps){
    if constexpr (MD_SORTED_AUDIT_PROBES)probe_count[lane]=0;
    a[lane]=lane?st.hi[offset+lane-1]:lower;
    b[lane]=lane<nr?st.lo[offset+lane]:upper;
  }
  __syncthreads();
  const int gap=lane/2;
  if(gap<gaps&&b[gap]>a[gap]){
    const double c=(lane&1)?b[gap]:a[gap];
    if(st.reuse_window_edges&&(lane&1)&&gap<nr)
      ends[lane]={st.flo[offset+gap],st.roots[offset+gap]};
    else if(st.reuse_window_edges&&!(lane&1)&&gap>0)
      ends[lane]={st.fhi[offset+gap-1],st.guard_roots[offset+gap-1]};
    else{ends[lane]=md::shape_evaluate(med,omega,c);++evals;}
    edges_reused=st.reuse_window_edges&&((lane&1)?gap<nr:gap>0);
    const double density=md::density_base(med,c);
    if(lane&1)density_b[gap]=density;else density_a[gap]=density;
  }
  __syncthreads();
  const unsigned stride=6*L+36;
  if(lane<gaps&&b[lane]>a[lane]){
    const auto sa=ends[2*lane],sb=ends[2*lane+1];
    if constexpr (MD_SORTED_AUDIT_PROBES){
      const int begin=continuation_probe_bound(speeds,6*L,a[lane],true);
      probe_start[lane]=begin;
      probe_count[lane]=continuation_probe_bound(speeds,6*L,b[lane],false)-begin;
    }
    sign[lane]=sa.f;
    minimum[lane]=fmin(fabs(sa.g),fabs(sb.g));
    unsigned issue=0;
    if(!md::shape_finite(sa)||!md::shape_finite(sb))issue=md::P_AUDIT_FAILED;
    else if(sa.f==0.||sb.f==0.){
      const bool interior=(sa.f==0.&&a[lane]>lower)||(sb.f==0.&&b[lane]<upper);
      issue=md::P_AUDIT_FAILED|(interior?md::P_REVIEW:0u);
    }else if((sa.f<0.)!=(sb.f<0.))issue=md::P_AUDIT_FAILED|md::P_REVIEW;
    if(issue)atomicMin(&first,2u*lane*stride+bool(issue&md::P_REVIEW));
  }
  __syncthreads();
  if constexpr (MD_SORTED_AUDIT_PROBES){
    if(!lane){
      prefix[0]=0;
      for(int j=0;j<gaps;++j)prefix[j+1]=prefix[j]+probe_count[j];
    }
  }
  const unsigned initial=first;
  __syncthreads();
  // A density quantile is evaluated only if its target belongs to the open
  // density interval, and its inverted speed belongs to the *same* open gap.
  // Never identify a gap from a clipped/interpolated speed alone.
  const int mid_end=gaps,density_end=mid_end+31;
  const int critical_end=density_end+(MD_SORTED_AUDIT_PROBES?prefix[gaps]:6*L);
  for(int i=lane;i<critical_end+2;i+=blockDim.x){
    int g=0;
    double c=0.;
    unsigned ordinal;
    double target=0.;
    const bool density=i>=mid_end&&i<density_end&&nhi>nlo;
    if(i<mid_end){
      g=i;c=a[g]+.5*(b[g]-a[g]);ordinal=1;
    }else if(i<density_end){
      const int n=i-mid_end+1;
      ordinal=1+n;
      if(density){
        target=nlo+(nhi-nlo)*n/32.;
        while(g<gaps&&!(b[g]>a[g]&&target>density_a[g]&&target<density_b[g]))++g;
        if(g==gaps)continue;
        const size_t tab=static_cast<size_t>(model)*TABLE;
        const double *coords=speeds+6*L;
        const bool saved=MD_SORTED_AUDIT_PROBES&&st.reuse_density&&nr<K&&coords[31]!=0.;
        if(st.profile){coord_hits+=saved;inversions+=!saved;}
        c=saved?coords[n-1]:md::inverse_density(med,st.tx+tab,st.tn+tab,st.nt[model],target);
      }else c=lower+(limit-lower)*n/32.;
    }else if(i<critical_end){
      const int n=i-density_end;
      if constexpr (MD_SORTED_AUDIT_PROBES){
        while(n>=prefix[g+1])++g;
        const int p=probe_start[g]+n-prefix[g];
        c=speeds[p];ordinal=33+static_cast<unsigned>(ordinals[p]);
      }else{
        const double body=(n%6<3)?med.vp[n/6]:med.vs[n/6];
        c=body*(1.+(n%3-1)*1e-7);
        ordinal=33+n;
      }
    }else{
      const int n=i-critical_end;
      c=st.seeds[2*model+n];ordinal=33+6*L+n;
    }
    const bool known_critical=MD_SORTED_AUDIT_PROBES&&i>=density_end&&i<critical_end;
    if(i>=mid_end&&!density&&!known_critical){
      while(g<gaps&&!(c>a[g]&&c<b[g]))++g;
    }
    if(g==gaps||!(b[g]>a[g])||(density&&!(c>a[g]&&c<b[g])))continue;
    const unsigned key=2u*(g*stride+ordinal);
    if(key>=initial)continue;
    const unsigned issue=md::continuation_gap_sample(med,omega,c,sign[g],minimum[g],evals);
    if(issue)atomicMin(&first,key+bool(issue&md::P_REVIEW));
  }
  __syncthreads();
  if(!lane&&first!=UINT_MAX)
    st.status[t]=md::P_AUDIT_FAILED|((first&1u)?md::P_REVIEW:0u);
  if(st.profile){
    add_sampling_stat(&st.stats[CONT_EDGES_REUSED],edges_reused);
    add_sampling_stat(&st.stats[CONT_DENSITY_INVERSIONS],inversions);
    add_sampling_stat(&st.stats[CONT_DENSITY_REUSED],coord_hits);
    add_sampling_stat(&st.stats[CONT_GAP_EVALS],evals);
    add_sampling_stat(&st.stats[CONT_GAPS],lane<gaps&&b[lane]>a[lane]);
  }
  add_sampling_stat(&st.stats[CONT_EVALS],evals);
}
