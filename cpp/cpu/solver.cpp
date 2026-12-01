// BSD-3-Clause. Complete FP64 multimode CPU backend, no CUDA dependency.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <exception>
#include <map>
#include <mutex>
#include <thread>
#include <vector>
#include "common/accuracy.hpp"
#include "common/physics.hpp"
#include "common/shape.hpp"
#include "common/group_velocity.hpp"
#include "cpu/continuation.hpp"

#ifndef MD_CPU_ANCHOR_COEFFICIENTS
#define MD_CPU_ANCHOR_COEFFICIENTS 0
#endif

namespace py=pybind11;
#include "cpu/continuity_screen.hpp"
using Array=py::array_t<double,py::array::c_style|py::array::forcecast>;
constexpr int CAP=2048;
using Point=std::pair<double,double>;
using Counters=std::array<unsigned long long,CPU_COUNTERS>;
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
const char *counter_names[]={"evaluations","extrema_proposals","brackets","adaptive_converged","dense_converged","unconverged","capacity_hits","near_cutoff","nonfinite","refinement_failed","searches","rejected_f","analytical_empty","range_empty","verification_traces","family_conflicts","early_accepts","verification_skipped","dense_coarse_accepted","dense_fine_escalated","trough_risks","shape_accepted","shape_subdivisions","shape_reused","shape_depth_limit","shape_work_limit","legacy_fallbacks","love_phase_accepted","love_phase_fallbacks",
  "continuation_anchor_traces","continuation_candidates","continuation_accepted","continuation_fallbacks",
  "continuation_audit_failed","continuation_evaluations","group_reused","continuation_derivative_roots",
  "continuation_derivative_evaluations","continuation_prescreen_skipped_roots",
  "continuation_window_evaluations","continuation_gap_evaluations",
  "continuation_window_refinements","continuation_gap_intervals",
  "continuation_density_inversions","continuation_density_coordinates_reused"};
static_assert(sizeof(counter_names)/sizeof(*counter_names)==CPU_COUNTERS);
extern "C" void md_dunkin_grid(const double*,const double*,const double*,const double*,int,int,const double*,int,double,double,int,double*);
extern "C" void md_dunkin_grid_f32(const double*,const double*,const double*,const double*,int,int,const double*,int,double,double,int,double*);
extern "C" double md_dunkin_point(const double*,const double*,const double*,const double*,int,double,double,int);

class Pool {
  std::vector<std::thread> workers;
  std::mutex mutex;
  std::condition_variable ready,done;
  std::function<void(size_t,int)> job;
  std::atomic<size_t> next{0};
  size_t count=0,generation=0;int finished=0;bool stop=false;
  std::exception_ptr failure;
 public:
  explicit Pool(int n){if(n<1||n>256)throw std::invalid_argument("threads must be 1..256");try{for(int id=0;id<n;++id)workers.emplace_back([this,id]{
    size_t seen=0;
    for(;;){
      {std::unique_lock<std::mutex> lock(mutex);ready.wait(lock,[&]{return stop||generation!=seen;});if(stop)return;seen=generation;}
      try{for(size_t i;(i=next.fetch_add(1))<count;)job(i,id);}
      catch(...){std::lock_guard<std::mutex> lock(mutex);if(!failure)failure=std::current_exception();next=count;}
      {std::lock_guard<std::mutex> lock(mutex);if(++finished==static_cast<int>(workers.size()))done.notify_one();}
    }
  });}catch(...){ {std::lock_guard<std::mutex> lock(mutex);stop=true;}ready.notify_all();for(auto&t:workers)t.join();throw;}}
  ~Pool(){ {std::lock_guard<std::mutex> lock(mutex);stop=true;}ready.notify_all();for(auto &t:workers)t.join(); }
  void run(size_t n,std::function<void(size_t,int)> f){
    {std::lock_guard<std::mutex> lock(mutex);job=std::move(f);count=n;next=0;finished=0;failure=nullptr;++generation;}
    ready.notify_all();std::unique_lock<std::mutex> lock(mutex);done.wait(lock,[&]{return finished==static_cast<int>(workers.size());});job=nullptr;if(failure)std::rethrow_exception(failure);
  }
};

struct Model {
  md::Medium view;
  std::vector<double> ia,ib,irho,irho2,tx,tn,sx;
  std::vector<md::ContinuationProbe> audit_probes;
  double seed,water_seed,anchor;
  bool sh_guide,graded;
};
// In finely sampled profiles most material velocities are interior points on
// a smooth gradient. Keep the full grid for abrupt contrasts, repeated
// waveguides, and layers thicker than half a shear wavelength.
bool graded_profile(const double *h,const double *vp,const double *vs,const double *rho,
                    int layers,double shortest_period){
  if(layers<32||vs[0]<=0.||!(shortest_period>0.))return false;
  for(int j=0;j<layers-1;++j)if(h[j]>.5*shortest_period*vs[j])return false;
  for(const double *values:{vp,vs,rho}){
    int previous=0,turns=0;
    for(int j=1;j<layers;++j){
      if(values[j]>1.25*values[j-1]||values[j-1]>1.25*values[j])return false;
      const int direction=(values[j]>values[j-1])-(values[j]<values[j-1]);
      if(direction){
        if(previous&&previous!=direction&&++turns>2)return false;
        previous=direction;
      }
    }
  }
  return true;
}

template<class Add>
void shape_seeds(const Model &model,double lo,double hi,bool graded,bool high,Add add){
  auto seed=[&](double c){if(c>lo&&c<hi&&std::isfinite(c))add(c);};
  const auto &m=model.view;
  const double anchor_hi=std::nextafter(m.vs[m.L-1],0.);
  const double origin=std::log(model.anchor),span=std::log(anchor_hi)-origin;
  const int cells=graded?8:128;
  for(int j=1;j<cells;++j)seed(std::exp(origin+span*j/cells));
  const int first=m.wave&&m.vs[0]==0.?1:0;
  for(int j=first;j<m.L;++j)for(const double *velocity:{m.vp,m.vs}){
    const double v=velocity[j];
    if(graded&&j>0&&j<m.L-1){
      // Retain turning points, including endpoints of a flat run.
      const double before=v-velocity[j-1],after=velocity[j+1]-v;
      if(before*after>0.||(before==0.&&after==0.))continue;
    }
    for(int side=-1;side<=1;++side)seed(v*(1.+side*1e-7));
  }
  seed(model.seed);seed(.9*model.seed);seed(model.water_seed);seed(.9*model.water_seed);
  if(high)for(double v:{model.seed,model.water_seed})for(double gap:{1e-7,1e-6,1e-5,1e-4,1e-3}){
    seed(v*(1.-gap));seed(v*(1.+gap));
  }
}
struct BracketRoot { double lo,hi,root; };
struct Scratch {
  std::vector<BracketRoot> refined;
  std::vector<md::ContinuationEdges> edges;
  std::vector<double> dense_values;
  int dense_cells=0;
  unsigned long long dense_cache_hits=0;
  unsigned long long refinement_cache_hits=0;
  unsigned long long auto_relaxed_leaves=0,graded_searches=0,graded_retries=0,graded_conflicts=0;
  int refinement_cache_limit=0;
  std::vector<Point> points,extra,cache,merged;
  std::vector<double> roots,previous,coarse,full,guarded,ka,kb,gammk;
  md::Medium medium{};
  bool profile=false;
  double sample_s=0.,inverse_s=0.,sort_s=0.,refine_s=0.,adaptive_s=0.,dense_s=0.;
  double window_s=0.,gap_s=0.;
  unsigned long long cache_hits=0,cache_misses=0;
  double sample_gap=0.;int risk=0;bool escalated=false;
  md::AccuracyPolicy policy{};
  Counters stats{};
  Scratch(){points.reserve(CAP);extra.reserve(CAP);cache.reserve(CAP);merged.reserve(CAP);}
};

inline void frequency_coefficients(const md::Medium &model,double omega,double *ka,double *kb,double *gammk){
  for(int j=0;j<model.L;++j){
    ka[j]=omega/model.vp[j];
    kb[j]=model.vs[j]==0.?0.:omega/model.vs[j];
    const double z=model.vs[j]/omega;
    gammk[j]=2.*z*z;
  }
}

inline void prepare_trace(const Model &model,double omega,Scratch &w){
  frequency_coefficients(model.view,omega,w.ka.data(),w.kb.data(),w.gammk.data());
  w.medium=model.view;w.medium.ka=w.ka.data();w.medium.kb=w.kb.data();w.medium.gammk=w.gammk.data();
}

#if MD_CPU_ANCHOR_COEFFICIENTS
// Richardson iteration uses the same fixed sequence of frequency offsets for
// every root at this anchor. Each worker owns storage only for this solve.
using AnchorBuffers=std::array<std::vector<double>,7>;
struct AnchorStencil {
  md::Medium central;
  AnchorBuffers *buffers;
  mutable std::array<bool,7> ready{};

  double polish(double omega,double c,double lo,double hi,int &evaluations) const {
    return md::group_polish(central,omega,c,lo,hi,evaluations);
  }
  md::GroupSamples sample(double omega,double c,double hc,double hw,int depth,int &evals) const {
    const int L=central.L;
    const double plus=omega*MD_EXP(hw),minus=omega*MD_EXP(-hw);
    auto &storage=(*buffers)[depth];
    if(!ready[depth]){
      storage.resize(6*L);
      double *p=storage.data(),*m=p+3*L;
      frequency_coefficients(central,plus,p,p+L,p+2*L);
      frequency_coefficients(central,minus,m,m+L,m+2*L);
      ready[depth]=true;
    }
    auto shifted=[&](double w,const double *p){
      md::Medium model=central;
      model.ka=p;model.kb=p+L;model.gammk=p+2*L;
      return md::shape_evaluate(model,w,c).g;
    };
    evals+=4;
    return {md::shape_evaluate(central,omega,c*MD_EXP(hc)).g,
            md::shape_evaluate(central,omega,c*MD_EXP(-hc)).g,
            shifted(plus,storage.data()),shifted(minus,storage.data()+3*L)};
  }
};
#endif

void group_window(const double *roots,int nr,int j,double lower,double upper,double rtol,
                  double &lo,double &hi,unsigned &flag){
  const double c=roots[j];
  lo=j?.5*(roots[j-1]+c):lower;
  hi=j+1<nr?.5*(c+roots[j+1]):upper;
  const bool close=(j&&c-roots[j-1]<=rtol*c)||(j+1<nr&&roots[j+1]-c<=rtol*roots[j+1]);
  flag=close?md::GROUP_CLOSE_ROOT:0u;
}

// Each integer multiple of pi crossed by the unwrapped SH phase labels one
// mode. Once a bracket spans just that multiple, the cheaper signed SH
// recurrence can finish the root to full precision.
bool graded_love_roots(const md::Medium &m,double omega,double lo,double hi,int K,
                       double tol,double *roots,int &nr,int &evals){
  const double pi=.5*md::two_pi<double>();
  const double pl=md::love_phase(m,omega,lo),ph=md::love_phase(m,omega,hi);
  evals+=2;nr=0;
  if(!std::isfinite(pl)||!std::isfinite(ph)||pl<ph||std::fabs(pl)>1048576.||std::fabs(ph)>1048576.)return false;
  for(int n=static_cast<int>(std::floor(pl/pi));n*pi>ph&&nr<K;--n){
    double a=lo,b=hi,pa=pl,pb=ph;
    const double target=n*pi;
    for(int iteration=0;pa>=target+pi||pb<=target-pi;++iteration){
      if(iteration==64)return false;
      const double mid=a+.5*(b-a);
      if(!(a<mid&&mid<b))return false;
      const double pm=md::love_phase(m,omega,mid);++evals;
      if(!std::isfinite(pm)||pm>pa||pm<pb)return false;
      if(pm>=target){a=mid;pa=pm;}else{b=mid;pb=pm;}
    }
    const double fa=md::evaluate(m,omega,a),fb=md::evaluate(m,omega,b);evals+=2;
    if(!std::isfinite(fa)||!std::isfinite(fb)||(fa!=0.&&fb!=0.&&std::signbit(fa)==std::signbit(fb)))
      return false;
    if(md::ambiguous_sh_cutoff(m,b,fb))return false;
    const double c=md::refine_root(m,omega,a,b,fa,fb,std::min(1e-8,tol),evals);
    if(!std::isfinite(c)||c<a||c>b||(nr&&c<=roots[nr-1]))return false;
    roots[nr++]=c;
  }
  return true;
}

void unique_points(std::vector<Point> &p);
bool collect_roots(const md::Medium &,double,Scratch &,int,double,bool,bool,std::vector<double>* = nullptr);
bool search_shape(const Model &model,double period,double lo,double hi,int K,double tol,double eta,Scratch &w,unsigned &flags,bool full_retry=false,std::vector<double>* witnesses=nullptr){
  const auto &m=w.medium;const double omega=md::two_pi<double>()/period;
  const bool exact=w.policy.accuracy==md::Accuracy::High;
  const double epsilon=exact?.015625:.25;
  const double floor=exact?0.:w.policy.close_root_rtol*(md::observation_accuracy(w.policy.accuracy)==md::Accuracy::Balanced?.5:1.);
  const bool auto_sampling=w.policy.accuracy==md::Accuracy::Auto&&eta<0.;
  if(auto_sampling)eta=.01;
  if(!exact)flags|=2048;
  w.roots.clear();++w.stats[10];
  const double nlo=model.tn.front()/period,nhi=model.tn[model.tx.size()-1]/period;
  const double start=std::floor(nlo/epsilon)+1.,need=std::ceil((nhi-nlo)/epsilon);
  if(!std::isfinite(need)){++w.stats[25];return false;}
  const double stop=nhi,covered=hi;
  int work=0;
  auto sample=[&](double c){++w.stats[0];++work;if(!w.profile)return md::shape_evaluate(m,omega,c);const auto t=Clock::now();auto s=md::shape_evaluate(m,omega,c);w.sample_s+=seconds(t);return s;};
  // A difficult graded trace can reuse already budgeted worker storage to
  // replay every original shape seed, without enlarging the model workspace.
  if(full_retry){
    w.extra.clear();w.extra.emplace_back(lo,0.);w.extra.emplace_back(hi,0.);
    shape_seeds(model,lo,hi,false,exact,[&](double c){w.extra.emplace_back(c,0.);});
    unique_points(w.extra);
  }
  const size_t seed_count=full_retry?w.extra.size():model.sx.size();
  auto coordinate=[&](size_t i){return full_retry?w.extra[i].first:model.sx[i];};
  md::ShapeSample left=sample(lo);
  std::array<md::ShapeNode,md::shape_depth+2> stack;
  size_t seed=0;double a=lo,density=start*epsilon,density_point=INFINITY;bool density_ready=false;
  while(a<hi){
    while(seed<seed_count&&coordinate(seed)<=a)++seed;
    const double static_point=seed<seed_count?coordinate(seed):INFINITY;
    while(density<stop){
      if(!density_ready){
        if(++work>md::shape_work){++w.stats[25];return false;}
        const auto begin=w.profile?Clock::now():Clock::time_point{};
        density_point=exact?md::shape_exact_seed(m,model.tx.data(),model.tn.data(),model.tx.size(),density*period,epsilon*period):md::shape_seed(model.tx.data(),model.tn.data(),model.tx.size(),density*period);
        if(w.profile)w.inverse_s+=seconds(begin);density_ready=true;
      }
      if(!std::isfinite(density_point)||density+epsilon==density){flags|=512;++w.stats[25];return false;}
      if(density_point>a)break;density+=epsilon;density_ready=false;
    }
    if(!(density<stop))density_point=INFINITY;
    const double b=std::fmin(static_point,density_point);
    if(b>covered||!std::isfinite(b)){++w.stats[25];return false;}
    const auto right=sample(b);int top=0;
    stack[top++]={a,b,left,sample(a+(b-a)*.5),right,0};left=right;
    while(top){
      const auto node=stack[--top];const double width=node.b-node.a;
      md::ShapeSample s[5]={node.s0,sample(node.a+.25*width),node.sm,sample(node.a+.75*width),node.s1};
      w.stats[23]+=3;
      if(work>md::shape_work){++w.stats[25];return false;}
      for(const auto &v:s)if(!md::shape_finite(v)){flags|=32;return false;}
      bool accept=md::shape_consistent(s,eta,!exact);
      bool bracket=false;for(int j=0;j<4;++j)if((s[j].f<0.)!=(s[j+1].f<0.)||s[j].f==0.)bracket=true;
      if(!accept&&exact&&bracket&&width<=.125*tol*node.b)accept=true;
      if(!accept&&floor>0.&&width<=floor*node.b){accept=true;flags|=4096;}
      if(!accept&&auto_sampling&&md::shape_auto_relaxed(s,node.b,m.vs[m.L-1])&&
         md::shape_consistent(s,.05)){
        accept=true;
        ++w.auto_relaxed_leaves;
      }
      if(!accept){
        if(node.depth>=md::shape_depth||node.a+.25*width<=node.a){++w.stats[24];return false;}
        if(work>md::shape_work){++w.stats[25];return false;}
        const double mid=node.a+.5*width;
        stack[top++]={mid,node.b,s[2],s[3],s[4],node.depth+1};
        stack[top++]={node.a,mid,s[0],s[1],s[2],node.depth+1};++w.stats[22];continue;
      }
      ++w.stats[21];w.points.clear();
      auto add_samples=[&]{
        for(int j=0;j<5;++j)w.points.emplace_back(node.a+j*.25*width,s[j].f);
      };
      // A fitted extremum is only a sampling proposal; acceptance still uses
      // signed original-function brackets and the original root refiner.
      for(int j=1;j<4;++j){
        if((s[j-1].f<0.)!=(s[j].f<0.)||(s[j].f<0.)!=(s[j+1].f<0.))continue;
        const double sign=s[j].f<0.?-1.:1.;
        const double u=sign*s[j-1].g,v=sign*s[j].g,z=sign*s[j+1].g;
        const double curvature=.5*(u+z)-v;
        if(!(curvature>0.&&v<u&&v<z))continue;
        const double offset=(u-z)/(4.*curvature);
        const double predicted=v-(z-u)*(z-u)/(16.*curvature);
        if(std::fabs(offset)>=1.||!(predicted<=0.||v<.1*std::fmax(u,z)))continue;
        const double c=node.a+(j+offset)*.25*width;
        const auto probe=sample(c);if(!md::shape_finite(probe)){flags|=32;return false;}
        if(w.points.empty())add_samples();
        w.points.emplace_back(c,probe.f);++w.stats[1];
        if(probe.f*sign<0.)flags|=4096;
        else{
          int ev=0;double candidate=0.;const auto begin=w.profile?Clock::now():Clock::time_point{};const auto minimum=md::shape_minimum(m,omega,node.a+(j-1)*.25*width,node.a+(j+1)*.25*width,sign,tol,candidate,ev);
          if(w.profile)w.sample_s+=seconds(begin);w.stats[0]+=ev;work+=ev;if(!md::shape_finite(minimum)){flags|=32;return false;}
          w.points.emplace_back(candidate,minimum.f);if(minimum.f*sign<0.)flags|=4096;
        }
      }
      if(w.points.empty()){
        // A sign bracket or an exact zero is required for a root or SH cutoff.
        if(!bracket&&s[4].f!=0.)continue;
        add_samples();
      }
      unique_points(w.points);
      if(node.b==hi&&md::ambiguous_sh_cutoff(m,w.points.back().first,w.points.back().second)){flags|=16;return false;}
      if(!collect_roots(m,omega,w,K,tol,true,node.b==hi,witnesses))return false;
      if(static_cast<int>(w.roots.size())>=K){
        if(md::has_close_roots(w.roots.data(),w.roots.size(),w.policy.close_root_rtol))flags|=4096;
        if(!exact)++w.stats[17];
        return true;
      }
    }
    a=b;
  }
  if(md::has_close_roots(w.roots.data(),w.roots.size(),w.policy.close_root_rtol))flags|=4096;
  if(!exact)++w.stats[17];
  return true;
}

double evaluate(const md::Medium &m,double omega,double c,Scratch &w){
  ++w.stats[0];if(!w.profile)return md::evaluate(m,omega,c);
  const auto t=Clock::now();double y=md::evaluate(m,omega,c);w.sample_s+=seconds(t);return y;
}
void unique_points(std::vector<Point> &p){
  std::sort(p.begin(),p.end(),[](const Point&a,const Point&b){return a.first<b.first;});
  p.erase(std::unique(p.begin(),p.end(),[](const Point&a,const Point&b){return a.first==b.first;}),p.end());
}

bool collect_roots(const md::Medium &m,double omega,Scratch &w,int K,double tol,bool first=true,bool last=true,std::vector<double>* witnesses){
  auto &p=w.points;auto &roots=w.roots;
  for(size_t i=0;i+1<p.size();++i){
    double a=p[i].first,b=p[i+1].first,fa=p[i].second,fb=p[i+1].second;
    if(!std::isfinite(fa)||!std::isfinite(fb))return false;
    if(fa==0.){
      if(fb==0.||(i>0&&p[i-1].second==0.))return false;
      if((i>0&&std::signbit(p[i-1].second)!=std::signbit(fb))||(first&&i==0)){
        if(static_cast<int>(roots.size())<K)roots.push_back(a);++w.stats[2];
      }else return false;
    }else if(fb!=0.&&std::signbit(fa)!=std::signbit(fb)){
      ++w.stats[2];
      if(static_cast<int>(roots.size())<K){
        double r=NAN;
        for(const auto &saved:w.refined)if(saved.lo==a&&saved.hi==b){r=saved.root;++w.refinement_cache_hits;break;}
        if(!std::isfinite(r)){
          int ev=0;const auto t=w.profile?Clock::now():Clock::time_point{};
          r=md::refine_root(m,omega,a,b,fa,fb,tol,ev);
          if(w.profile)w.refine_s+=seconds(t);w.stats[0]+=ev;
          if(!std::isfinite(r)){++w.stats[9];return false;}
          if(static_cast<int>(w.refined.size())<w.refinement_cache_limit)w.refined.push_back({a,b,r});
        }
        roots.push_back(r);
        if(witnesses)witnesses->push_back(r);
      }
    }
  }
  if(last&&p.size()>1&&p.back().second==0.){
    if(p[p.size()-2].second==0.)return false;
    if(static_cast<int>(roots.size())<K)roots.push_back(p.back().first);
  }
  return true;
}

bool search_adaptive(const Model &model,double period,double lo,double hi,double delta,int K,double tol,Scratch &w,unsigned &flags,bool shifted=false){
  const auto &m=w.medium;const double freq=1./period,omega=md::two_pi<double>()/period;
  const double nlo=freq*md::density_base(m,lo),nhi=freq*md::density_base(m,hi),step=delta*.25;
  const double count=std::ceil(std::fmax(0.,nhi-nlo)/step);
  w.roots.clear();w.points.clear();
  if(!std::isfinite(count)||count>CAP-64-6*m.L-1){flags|=8;++w.stats[6];return false;}
  ++w.stats[10];
  auto point=[&](double c){
    if(c<lo||c>hi||!std::isfinite(c))return;
    auto it=std::lower_bound(w.cache.begin(),w.cache.end(),Point(c,-INFINITY));
    const bool hit=it!=w.cache.end()&&it->first==c;
    if(w.profile){if(hit)++w.cache_hits;else ++w.cache_misses;}
    const double f=hit?it->second:evaluate(m,omega,c,w);
    w.points.emplace_back(c,f);
  };
  for(int j=0;j<64;++j)point(lo+(hi-lo)*(shifted&&j>0&&j<63?(j-.5)/62.:j/63.));
  for(int j=0;j<m.L;++j)for(double v:{m.vp[j],m.vs[j]})for(int side=-1;side<=1;++side)point(v*(1.+side*1e-7));
  point(model.seed);
  if(!m.wave&&m.vs[0]==0.)point(model.water_seed);
  for(int j=1;j<=static_cast<int>(count);++j){
    const double target=(nlo+(j-(shifted?.5:0.))*step)/freq;
    if(target<model.tn[model.tx.size()-1]){
      const auto t=w.profile?Clock::now():Clock::time_point{};
      const double c=md::inverse_density(m,model.tx.data(),model.tn.data(),model.tx.size(),target);
      if(w.profile)w.inverse_s+=seconds(t);
      if(!std::isfinite(c)||std::fabs(freq*(md::density_base(m,c)-target))>delta*1e-3){flags|=512;return false;}
      point(c);
    }
  }
  auto sort_start=w.profile?Clock::now():Clock::time_point{};
  unique_points(w.points);if(w.profile)w.sort_s+=seconds(sort_start);
  if(w.points.size()>CAP){flags|=8;++w.stats[6];return false;}
  for(int round=0;round<3;++round){
    w.extra.clear();
    for(size_t i=0;i+2<w.points.size();++i){
      double x1=w.points[i].first,x2=w.points[i+1].first,x3=w.points[i+2].first;
      double f1=w.points[i].second,f2=w.points[i+1].second,f3=w.points[i+2].second;
      if(!std::isfinite(f1)||!std::isfinite(f2)||!std::isfinite(f3)){flags|=32;++w.stats[8];return false;}
      double scale=std::fmax(std::fabs(f1),std::fmax(std::fabs(f2),std::fabs(f3)));
      if(scale==0.){flags|=32;++w.stats[8];return false;}
      double s1=(f2/scale-f1/scale)/(x2-x1),s2=(f3/scale-f2/scale)/(x3-x2);
      double a=(s2-s1)/(x3-x1),x=NAN;
      if(std::isfinite(a)&&std::fabs(a)>64.*2.220446049250313e-16/((x3-x1)*(x3-x1)))x=(x1+x2)*.5-s1/(2.*a);
      if(!std::isfinite(x)&&std::fabs(f2)<.05)x=(x1+x3)*.5;
      double gap=16.*2.220446049250313e-16*std::fmax(1.,std::fabs(x2));
      if(!(x>x1+gap&&x<x3-gap)||std::fabs(x-x2)<=gap)continue;
      ++w.stats[1];w.extra.emplace_back(x,evaluate(m,omega,x,w));
    }
    if(w.extra.empty())break;
    if(w.points.size()+w.extra.size()>CAP){flags|=8;++w.stats[6];return false;}
    sort_start=w.profile?Clock::now():Clock::time_point{};
    std::sort(w.extra.begin(),w.extra.end());
    w.merged.clear();
    std::merge(w.points.begin(),w.points.end(),w.extra.begin(),w.extra.end(),std::back_inserter(w.merged));
    w.points.swap(w.merged);
    w.points.erase(std::unique(w.points.begin(),w.points.end(),[](const Point&a,const Point&b){return a.first==b.first;}),w.points.end());
    if(w.profile)w.sort_s+=seconds(sort_start);
  }
  if(w.policy.reuse_refinement){
    // Bounded union across density levels/families. Only exact FP64 velocity
    // keys are reused, scoped to this model-period trace.
    w.extra.clear();size_t i=0,j=0;
    while((i<w.cache.size()||j<w.points.size())&&w.extra.size()<CAP){
      if(j==w.points.size()||(i<w.cache.size()&&w.cache[i].first<w.points[j].first))w.extra.push_back(w.cache[i++]);
      else if(i==w.cache.size()||w.points[j].first<w.cache[i].first)w.extra.push_back(w.points[j++]);
      else{w.extra.push_back(w.points[j++]);++i;}
    }
    if(i==w.cache.size()&&j==w.points.size())w.cache.swap(w.extra);
    else w.cache=w.points;
  }else w.cache=w.points;
  if(!w.points.empty()&&md::ambiguous_sh_cutoff(m,w.points.back().first,w.points.back().second)){flags|=16;return false;}
  if(!collect_roots(m,omega,w,K,tol)){flags|=32;++w.stats[8];return false;}
  return true;
}

bool search_dense(const Model &model,double period,double lo,double hi,int factor,int K,double tol,Scratch &w,unsigned &flags){
  const auto &m=w.medium;double need=md::dense_workload(m,period,lo,hi);
  w.roots.clear();++w.stats[10];
  if(!std::isfinite(need)||need>524288.){flags|=8;++w.stats[6];return false;}
  int cells=32768;while(cells<need)cells*=2;cells*=factor;
  w.sample_gap=cells>0?(hi-lo)/cells:0.;w.risk=0;
  const double omega=md::two_pi<double>()/period;
  const int tile=w.policy.cpu_dense_tile;
  for(int start=0;start<cells;){
    w.points.clear();int n=std::min(tile,cells-start+1);
    for(int j=0;j<n;++j){
      const int index=start+j;double c=lo+(hi-lo)*index/cells,value;
      const int cached=factor==1?index:index/2;
      const bool reusable=w.policy.reuse_refinement&&w.dense_cells>0
        &&(cells==w.dense_cells||(cells==2*w.dense_cells&&index%2==0))
        &&cached<static_cast<int>(w.dense_values.size())
        &&lo+(hi-lo)*cached/w.dense_cells==c;
      if(reusable){value=w.dense_values[cached];++w.dense_cache_hits;}
      else value=evaluate(m,omega,c,w);
      if(w.policy.reuse_refinement&&factor==1&&index<32769){
        if(w.dense_cells!=cells){w.dense_values.clear();w.dense_cells=cells;}
        if(index==static_cast<int>(w.dense_values.size()))w.dense_values.push_back(value);
      }
      w.points.emplace_back(c,value);
    }
    // An exact zero at an internal tile boundary needs its right neighbour
    // for the sign test. Extend an optimized tile instead of treating that
    // zero as an ambiguous left endpoint on the next tile.
    if(n<CAP&&start+n<cells+1&&w.points.back().second==0.){
      const double c=lo+(hi-lo)*(start+n)/cells;
      w.points.emplace_back(c,evaluate(m,omega,c,w));++n;
    }
    if(start+n==cells+1&&md::ambiguous_sh_cutoff(m,w.points.back().first,w.points.back().second)){flags|=16;return false;}
    if(!collect_roots(m,omega,w,K,tol,start==0,start+n==cells+1)){flags|=32;++w.stats[8];return false;}
    // Both dense levels retain their full-window spacing. Higher roots cannot
    // change an already collected ascending K-root prefix; root_count is
    // explicitly capped at K. No test of the requested prefix is removed.
    if(static_cast<int>(w.roots.size())>=K)break;
    start+=n-1;
  }
  return true;
}


// The logarithmic grid's maximum relative cell width is tied directly to the
// observational close-root threshold. A missed even root pair inside one cell
// is below that scale; every approximate trace remains explicitly marked.
bool search_observation(const Model &model,double period,double lo,double hi,int K,double tol,Scratch &w,unsigned &flags){
  const auto &m=w.medium;const double omega=md::two_pi<double>()/period;
  const double target=w.policy.close_root_rtol*(md::observation_accuracy(w.policy.accuracy)==md::Accuracy::Balanced?.5:1.);
  const double span=std::log(hi)-std::log(lo),need=std::ceil(span/std::log1p(target));
  flags|=2048;w.roots.clear();++w.stats[10];
  if(!std::isfinite(need)||need>524288.){flags|=8;++w.stats[6];return false;}
  const int cells=std::max(1,static_cast<int>(need));const double step=span/cells,origin=std::log(lo);
  auto coordinate=[&](int i){return i==0?lo:(i==cells?hi:std::exp(origin+step*i));};
  for(int start=0;start<cells;){
    w.points.clear();int end=std::min(cells,start+63);
    for(int j=start;j<=end;++j){double c=coordinate(j);w.points.emplace_back(c,evaluate(m,omega,c,w));}
    if(end<cells&&w.points.back().second==0.){++end;double c=coordinate(end);w.points.emplace_back(c,evaluate(m,omega,c,w));}
    const double left=w.points.front().first,right=w.points.back().first;
    auto add=[&](double c){if(c>left&&c<right)w.points.emplace_back(c,evaluate(m,omega,c,w));};
    const size_t original=w.points.size();
    const int top=m.wave&&m.vs[0]==0.?1:0;
    for(int j=top;j<m.L;++j)for(double v:{m.vp[j],m.vs[j]})for(int side=-1;side<=1;++side)add(v*(1.+side*1e-7));
    add(model.seed);if(m.vs[0]==0.&&!m.wave)add(model.water_seed);
    if(w.points.size()!=original)unique_points(w.points);
    for(size_t j=1;j+1<w.points.size();++j){
      const double a=w.points[j-1].second,b=w.points[j].second,c=w.points[j+1].second;
      if((a<0.)==(b<0.)&&(b<0.)==(c<0.)&&std::fabs(b)<.05&&std::fabs(b)<std::fabs(a)&&std::fabs(b)<std::fabs(c)){flags|=4096;break;}
    }
    if(end==cells&&md::ambiguous_sh_cutoff(m,w.points.back().first,w.points.back().second)){flags|=16;return false;}
    if(!collect_roots(m,omega,w,K,tol,start==0,end==cells)){flags|=32;++w.stats[8];return false;}
    if(static_cast<int>(w.roots.size())>=K)break;
    start=end;
  }
  if(md::has_close_roots(w.roots.data(),w.roots.size(),w.policy.close_root_rtol))flags|=4096;
  ++w.stats[17];return true;
}

class CpuSolver {
  int threads_;Pool pool;std::vector<Scratch> work;
  CpuContinuation plan;
  std::vector<Model> models;md::AccuracyPolicy policy_;
  const bool reuse_density_=[]{const char *v=std::getenv("MODISP_CPU_DENSITY_COORDS");return v&&std::string(v)=="1";}();
  bool share_anchor_coefficients_=true;
  bool shape_;double sampling_rtol_;int secular_,refinement_,love_phase_;
 public:
  void use_anchor_coefficients(bool enable){share_anchor_coefficients_=enable;}
  CpuSolver(int threads,int accuracy,double period_threshold,double close_root_rtol,bool shape=false,double sampling_rtol=.001,int secular=0,int refinement=1,int love_phase=1):threads_(threads),pool(threads),work(threads),
    policy_(md::make_accuracy_policy(accuracy,period_threshold,close_root_rtol)),shape_(shape),sampling_rtol_(sampling_rtol),secular_(secular),refinement_(refinement),love_phase_(love_phase){if(refinement<0||refinement>2||love_phase<0||love_phase>1)throw py::value_error("invalid refinement or Love strategy");if(threads<1||threads>256)throw py::value_error("threads must be 1..256");if(secular<0||secular>1)throw py::value_error("secular must be 0 (dunkin) or 1 (fast)");}
  py::tuple run(Array h,Array vp,Array vs,Array rho,Array periods,Array bounds,int modes,int wave,bool automatic,double tol,double accept,bool profile=false,bool compute_group=false,double group_rtol=.001,bool canonical_lower=false,bool continuation=false,int anchor_stride=4){
    if(h.ndim()!=2||h.shape(0)<1||h.shape(1)<1)throw py::value_error("model must be [B,L]");
    int B=h.shape(0),L=h.shape(1),nf=periods.size(),K=modes+2;
    for(auto *a:{&vp,&vs,&rho})if(a->ndim()!=2||a->shape(0)!=B||a->shape(1)!=L)throw py::value_error("model shapes differ");
    if(periods.ndim()!=1||nf<1||bounds.ndim()!=2||bounds.shape(0)!=B||bounds.shape(1)!=2||modes<1||L>256)throw py::value_error("invalid CPU geometry");
    if(!(group_rtol>0.)||!std::isfinite(group_rtol))throw py::value_error("group_rtol must be finite and positive");
    bool continuing=continuation&&policy_.accuracy!=md::Accuracy::High&&nf>=8;
    if(continuation&&anchor_stride<2)throw py::value_error("anchor_stride must be at least 2");
    if(continuing){
      const double *p=periods.data();
      for(int f=0;f<nf;++f)if(!std::isfinite(p[f])||!(p[f]>0.)||(f&&!(p[f]>p[f-1])))
        throw py::value_error("native continuation periods must be finite, positive, sorted and unique");
      continuing=plan.prepare(p,nf,anchor_stride,B,K);
    }
    py::array_t<unsigned> prediction;
    unsigned *pred_flags=nullptr;
    if(continuation){
      prediction=py::array_t<unsigned>({B,nf});
      pred_flags=prediction.mutable_data();
      std::fill_n(pred_flags,static_cast<size_t>(B)*nf,md::P_BYPASSED);
    }
    py::array_t<double> output({B,modes,nf});py::array_t<unsigned> flags({B,nf});
    py::array_t<int> levels({B,nf}),counts({B,nf});
    double *velocity_data=output.mutable_data();
    unsigned *flags_data=flags.mutable_data();
    int *levels_data=levels.mutable_data(), *counts_data=counts.mutable_data();
    py::array_t<double> group_output;
    py::array_t<unsigned> group_flags;
    double *group_data=nullptr;unsigned *group_flag_data=nullptr;
    std::vector<double> group_lower,group_upper;
    if(compute_group){
      group_output=py::array_t<double>({B,modes,nf});group_flags=py::array_t<unsigned>({B,modes,nf});
      group_data=group_output.mutable_data();group_flag_data=group_flags.mutable_data();
      group_lower.resize(static_cast<size_t>(B)*modes*nf);
      group_upper.resize(static_cast<size_t>(B)*modes*nf);
    }
    std::vector<unsigned long long> group_evaluations(threads_,0),group_invalid(threads_,0);
    if(models.size()<static_cast<size_t>(B))models.resize(B);
    double prepare_s=0.,solve_s=0.,group_s=0.,anchor_s=0.,slope_s=0.,target_s=0.;
    {
      py::gil_scoped_release release;
      for(auto &w:work){w.stats.fill(0);w.profile=profile;w.policy=policy_;w.sample_gap=0.;w.risk=0;w.escalated=false;w.window_s=w.gap_s=w.sample_s=w.inverse_s=w.sort_s=w.refine_s=w.adaptive_s=w.dense_s=0.;w.cache_hits=w.cache_misses=w.refinement_cache_hits=w.dense_cache_hits=0;
        w.auto_relaxed_leaves=w.graded_searches=w.graded_retries=w.graded_conflicts=0;
        if(policy_.reuse_refinement)w.dense_values.reserve(32769);
        w.refinement_cache_limit=policy_.reuse_refinement?16*K:0;
        w.refined.reserve(w.refinement_cache_limit);
        for(auto *v:{&w.roots,&w.previous,&w.coarse,&w.full,&w.guarded})v->reserve(K);
        w.ka.resize(L);w.kb.resize(L);w.gammk.resize(L);
        if(continuing)w.edges.resize(K);}
      auto stage_start=profile?Clock::now():Clock::time_point{};
      const double shortest_period=*std::min_element(periods.data(),periods.data()+nf);
      pool.run(B,[&](size_t i,int){
        auto &q=models[i];q.ia.resize(L);q.ib.resize(L);q.irho.resize(L);q.irho2.resize(L);const size_t off=i*L;
        q.view={h.data()+off,vp.data()+off,vs.data()+off,rho.data()+off,q.ia.data(),q.ib.data(),L,wave,nullptr,nullptr,nullptr,q.irho.data(),q.irho2.data(),secular_,refinement_};
        q.sh_guide=!wave||md::sh_has_guide(q.view);
        const double lo=bounds.data()[2*i],hi=bounds.data()[2*i+1];
        q.graded=shape_&&automatic&&!continuation&&sampling_rtol_<0.&&policy_.accuracy==md::Accuracy::Auto&&
                 hi==std::nextafter(q.view.vs[L-1],0.)&&
                 graded_profile(q.view.h,q.view.vp,q.view.vs,q.view.rho,L,shortest_period);
        if(hi<=lo||(hi>lo&&!q.sh_guide))return;
        for(int j=0;j<L;++j){const double rj=rho.data()[off+j];q.ia[j]=1./(vp.data()[off+j]*vp.data()[off+j]);q.ib[j]=vs.data()[off+j]==0.?0.:1./(vs.data()[off+j]*vs.data()[off+j]);q.irho[j]=1./rj;q.irho2[j]=q.irho[j]*q.irho[j];}
        const int top=q.view.vs[0]==0.?1:0;
        q.seed=wave?q.view.vs[top]:md::rayleigh_reference(q.view.vp[top],q.view.vs[top]);
        q.water_seed=(!wave&&top)?md::scholte_reference(q.view.vp[0],q.view.rho[0],q.view.vp[1],q.view.vs[1],q.view.rho[1]):NAN;
        if(continuing){
          auto &probes=q.audit_probes;
          probes.clear();probes.reserve(6*L);
          int ordinal=0;
          for(int j=0;j<L;++j)for(double v:{q.view.vp[j],q.view.vs[j]})
            for(int side=-1;side<=1;++side,++ordinal){
              const double c=v*(1.+side*1e-7);
              if(c>lo&&c<hi)probes.push_back({c,ordinal});
            }
          std::sort(probes.begin(),probes.end(),[](const auto &a,const auto &b){
            return a.speed<b.speed||(a.speed==b.speed&&a.ordinal<b.ordinal);
          });
          probes.erase(std::unique(probes.begin(),probes.end(),[](const auto &a,const auto &b){
            return a.speed==b.speed;
          }),probes.end());
        }
        if(shape_ || continuing || policy_.accuracy==md::Accuracy::High){
          q.tx.clear();q.tn.clear();q.tx.reserve(129+2*L);q.tn.reserve(129+2*L+(shape_&&continuing&&reuse_density_?31:0));
          for(int j=0;j<129;++j)q.tx.push_back(lo+(hi-lo)*j/128.);
          for(int j=0;j<L;++j)for(double c:{q.view.vp[j],q.view.vs[j]})if(c>lo&&c<hi)q.tx.push_back(c);
          std::sort(q.tx.begin(),q.tx.end());q.tx.erase(std::unique(q.tx.begin(),q.tx.end()),q.tx.end());
          for(double c:q.tx)q.tn.push_back(md::density_base(q.view,c));
        }
        if(shape_){
          q.sx.clear();q.sx.reserve(6*L+174-(continuing&&reuse_density_?31:0));q.sx.push_back(lo);q.sx.push_back(hi);
          const double model_lower=automatic&&canonical_lower?lo:md::automatic_lower(q.view);
          q.anchor=model_lower>0.&&std::isfinite(model_lower)?std::fmin(lo,model_lower):lo;
          shape_seeds(q,lo,hi,q.graded,policy_.accuracy==md::Accuracy::High,[&](double c){q.sx.push_back(c);});
          std::sort(q.sx.begin(),q.sx.end());q.sx.erase(std::unique(q.sx.begin(),q.sx.end()),q.sx.end());
        }
      });
      if(profile){prepare_s=seconds(stage_start);stage_start=Clock::now();}
      auto solve_global=[&](size_t t,int id){
        auto &w=work[id];const int i=t/nf,f=t%nf;auto &model=models[i];
        const double lo=bounds.data()[2*i],hi=bounds.data()[2*i+1],period=periods.data()[f];
        const size_t output_offset=static_cast<size_t>(i)*modes*nf+f;
        const bool range_empty=hi<=lo, analytical_empty=hi>lo&&!model.sh_guide;
        if(range_empty||analytical_empty){
          for(int m=0;m<modes;++m)velocity_data[output_offset+static_cast<size_t>(m)*nf]=NAN;
          flags_data[t]=0;
          levels_data[t]=range_empty?-4:-3;
          counts_data[t]=0;
          ++w.stats[range_empty?13:12];
          return;
        }
        unsigned word=0;bool ready=false,previous_ok=false;int level=-1;
        w.cache.clear();w.previous.clear();w.refined.clear();w.dense_values.clear();w.dense_cells=0;
        const double omega=md::two_pi<double>()/period;
        prepare_trace(model,omega,w);
        bool shifted_companion=false;
        auto search=[&](bool guarded,int begin=0){
        previous_ok=false;w.previous.clear();w.escalated=false;
        auto &coarse=w.coarse;coarse.clear();bool coarse_ok=false;
        for(int lev=begin;lev<6;++lev){
          const double low=automatic&&lev<2?fmin((lev==0?4.:2.)*lo,(lo+hi)*.5):lo;
          double adaptive_hi=hi;
          // A valid Kth bracket bounds the ascending prefix. Retain a margin
          // much wider than refinement error, and never narrow after a failed
          // sample/capacity check. Dense fallbacks keep the original window.
          if(guarded&&lev>0&&lev<4&&previous_ok&&static_cast<int>(w.previous.size())==K&&!(word&(8|32|64|512)))adaptive_hi=std::fmin(hi,w.previous.back()*(1.+4.*tol));
          const auto t=profile?Clock::now():Clock::time_point{};
          bool ok=lev<4?search_adaptive(model,period,low,adaptive_hi,.5/(1<<lev),K,tol,w,word,guarded&&shifted_companion)
                       :search_dense(model,period,lo,hi,lev==4?1:2,K,tol,w,word);
          if(profile){if(lev<4)w.adaptive_s+=seconds(t);else w.dense_s+=seconds(t);}
          bool same=ok&&previous_ok&&w.roots.size()==w.previous.size();
          for(size_t m=0;m<w.roots.size()&&same;++m){same=md::roots_agree(w.roots[m],w.previous[m],tol);if(m&&!(w.roots[m]>w.roots[m-1]))same=false;}
          if(lev==0&&ok){coarse=w.roots;coarse_ok=true;}
          if(lev==3&&(word&(8|32|64|512)))same=false;
          if(same&&(lev==3||lev==5)&&coarse_ok&&!md::contains_witnesses(w.roots.data(),w.roots.size(),coarse.data(),coarse.size(),K,tol)){
            same=false;if(!(word&1024))++w.stats[15];word|=1024;
          }
          // Every preset retains all densities and the high dense pair.
          if(same&&(lev==3||lev==5))return lev;
          if(lev==4)w.escalated=true;
          previous_ok=ok;w.previous=w.roots;
        }return -1;};
        bool shape_ok=false,graded_conflict=false;unsigned shape_diagnostics=0;
        if(wave&&love_phase_){
          w.roots.resize(K);int nr=0,ev=0;
          shape_ok=model.graded&&graded_love_roots(w.medium,omega,lo,hi,K,tol,w.roots.data(),nr,ev);
          if(!shape_ok)shape_ok=md::love_phase_roots(w.medium,omega,lo,hi,K,tol,w.roots.data(),nr,ev);
          w.stats[0]+=ev;
          if(shape_ok){w.roots.resize(nr);level=11;++w.stats[27];w.stats[2]+=nr;
            if(md::has_close_roots(w.roots.data(),nr,w.policy.close_root_rtol))word|=4096;}
          else{w.roots.clear();word|=16384;++w.stats[28];}
        }
        if(shape_&&!shape_ok){
          const auto begin=profile?Clock::now():Clock::time_point{};
          unsigned attempt=0;
          const auto relaxed_before=w.auto_relaxed_leaves;
          if(model.graded)w.guarded.clear();
          shape_ok=search_shape(model,period,lo,hi,K,model.graded?std::min(tol,1e-7):tol,sampling_rtol_,w,attempt,
                                false,model.graded?&w.guarded:nullptr);
          if(model.graded){
            ++w.graded_searches;
            if(!shape_ok||md::has_close_roots(w.roots.data(),w.roots.size(),w.policy.close_root_rtol)){
              ++w.graded_retries;attempt=0;
              if(!shape_ok)w.guarded.clear();
              w.full.clear();w.auto_relaxed_leaves=relaxed_before;
              const double shape_tol=std::min(tol,1e-7);
              shape_ok=search_shape(model,period,lo,hi,K,shape_tol,sampling_rtol_,w,attempt,true,&w.full);
              if(!shape_ok)w.full.clear();
              // Only a completed solve supplies witnesses, and only roots
              // refined inside signed brackets are recorded. A new lower root
              // may legitimately displace the highest root of a complete prefix.
              graded_conflict=!w.guarded.empty()&&(!shape_ok||!md::contains_witnesses(
                  w.roots.data(),w.roots.size(),w.guarded.data(),w.guarded.size(),K,shape_tol));
              if(graded_conflict){
                shape_ok=false;word|=1024;++w.stats[15];++w.graded_conflicts;
              }
            }
          }
          if(shape_ok){
            word|=attempt;
            if(w.auto_relaxed_leaves!=relaxed_before)word|=1u<<17;
            level=8+static_cast<int>(md::observation_accuracy(w.policy.accuracy));
          }
          else{shape_diagnostics=attempt;++w.stats[26];w.roots.clear();}
          if(profile)w.adaptive_s+=seconds(begin);
        }
        if(graded_conflict){
          // Require agreement of the two original dense levels, and account
          // for witnesses from both completed adaptive searches.
          level=search(false,4);
          for(const auto *witness:{&w.guarded,&w.full})
            if(level>=0&&!md::contains_witnesses(w.roots.data(),w.roots.size(),witness->data(),witness->size(),K,tol))
              level=-1;
        }else if(!shape_ok&&w.policy.accuracy!=md::Accuracy::High){
          const auto begin=profile?Clock::now():Clock::time_point{};
          level=search_observation(model,period,lo,hi,K,tol,w,word)?(md::observation_accuracy(w.policy.accuracy)==md::Accuracy::Balanced?6:7):-1;
          if(profile)w.dense_s+=seconds(begin);
        }else if(!shape_ok)level=search(false);
        if(level>=1&&level<=3&&!(word&(8|32|64|512))){
          {
            ++w.stats[14];auto &full=w.full;full=w.roots;
            shifted_companion=static_cast<int>(full.size())<K;
            int check_level=search(true);bool same=check_level>=0&&full.size()==w.roots.size();
            for(size_t m=0;m<full.size()&&same;++m)same=md::roots_agree(full[m],w.roots[m],tol);
            if(same)level=std::max(level,check_level);
            else{
              if(!(word&1024))++w.stats[15];word|=1024;
              if(check_level<0)level=-1;
              else{auto &guarded=w.guarded;guarded=w.roots;level=search(false,4);
                if(level>=0&&(!md::contains_witnesses(w.roots.data(),w.roots.size(),full.data(),full.size(),K,tol)||!md::contains_witnesses(w.roots.data(),w.roots.size(),guarded.data(),guarded.size(),K,tol)))level=-1;
              }
            }
          }
        }
        ready=level>=0;
        if(ready)++w.stats[((level>=1&&level<=3)||level>=8)?3:4];
        if(!ready){word|=4;++w.stats[5];}
        bool cutoff=false;
        for(int m=0;m<modes;++m){
          double root=ready&&m<static_cast<int>(w.roots.size())?w.roots[m]:NAN;
          if(std::isfinite(root)&&root>=.99*model.view.vs[L-1])cutoff=true;
          if(std::isfinite(root)&&accept<1.){double value=evaluate(w.medium,omega,root,w);if(!std::isfinite(value)||std::fabs(value)>accept){root=NAN;word|=128;++w.stats[11];}}
          velocity_data[output_offset+static_cast<size_t>(m)*nf]=root;
          if(compute_group&&std::isfinite(root)){
            const size_t cell=output_offset+static_cast<size_t>(m)*nf;
            group_window(w.roots.data(),static_cast<int>(w.roots.size()),m,lo,hi,policy_.close_root_rtol,
                         group_lower[cell],group_upper[cell],group_flag_data[cell]);
          }
        }
        if(shape_&&!shape_ok)word|=8192|shape_diagnostics;
        if(cutoff)word|=16;if(word&16)++w.stats[7];flags_data[t]=word;
        // Private marker consumed by the Python wrapper before publication.
        // A verifier without the signed guard roots cannot resolve this row.
        levels_data[t]=graded_conflict&&!ready?-5:level;
        counts_data[t]=ready?w.roots.size():-1;
      };
      if(!continuing){
        pool.run(static_cast<size_t>(B)*nf,solve_global);
      }else{
        const int na=static_cast<int>(plan.anchors.size()), nt=static_cast<int>(plan.targets.size());
        const double *p=periods.data();
        auto phase_start=stage_start;
        pool.run(static_cast<size_t>(B)*na,[&](size_t slot,int id){
          const int i=slot/na,f=plan.anchors[slot%na];
          const size_t t=static_cast<size_t>(i)*nf+f;
          solve_global(t,id);
          pred_flags[t]=md::P_ANCHOR;
          ++work[id].stats[CONT_ANCHORS];
          double *roots=plan.roots.data()+slot*K;
          const int nr=counts_data[t];
          if(nr>0)std::copy_n(work[id].roots.data(),nr,roots);
          plan.safe[slot]=md::continuation_source_safe(roots,nr,K,flags_data[t],policy_.close_root_rtol);
        });
        if(profile){anchor_s=seconds(phase_start);phase_start=Clock::now();}
#if MD_CPU_ANCHOR_COEFFICIENTS
        std::vector<AnchorBuffers> anchor_buffers(share_anchor_coefficients_ ? threads_ : 0);
#endif
        pool.run(static_cast<size_t>(B)*na,[&](size_t slot,int id){
          const int i=slot/na,s=slot%na,f=plan.anchors[s];
          if(!s&&reuse_density_){
            // The density table is complete before tangent jobs begin. Only
            // this job writes its model's suffix, and targets start after join.
            // Adaptive shape seeds require at most 6*L+133 entries outside high
            // accuracy, so 31 reserved doubles can move to the density table.
            auto &q=models[i];
            const auto nt=q.tx.size();
            if(nt&&q.tn.size()==nt&&q.tn.capacity()>=nt+31){
              int uses=0;
              for(int k=1;k<na&&uses<2;++k){
                const size_t left=static_cast<size_t>(i)*nf+plan.anchors[k-1];
                const int nr=counts_data[left];
                if(nr>0&&nr<K&&nr==counts_data[static_cast<size_t>(i)*nf+plan.anchors[k]]&&
                   plan.safe[slot+k-1]&&plan.safe[slot+k])uses+=plan.anchors[k]-plan.anchors[k-1]-1;
              }
              if(uses>=2){
                const double lo=bounds.data()[2*i],hi=bounds.data()[2*i+1];
                const double nlo=md::density_base(q.view,lo),nhi=md::density_base(q.view,hi);
                if(nhi>nlo){
                  q.tn.resize(nt+31);
                  if(profile)work[id].stats[CONT_DENSITY_INVERSIONS]+=31;
                  for(int n=1;n<32;++n)q.tn[nt+n-1]=md::inverse_density(q.view,q.tx.data(),q.tn.data(),nt,nlo+(nhi-nlo)*n/32.);
                }
              }
            }
          }
          const size_t t=static_cast<size_t>(i)*nf+f;
          const int nr=counts_data[t];
          const auto usable=[&](int other){
            return std::abs(plan.anchors[other]-f)>1&&plan.safe[static_cast<size_t>(i)*na+other]&&
                   counts_data[static_cast<size_t>(i)*nf+plan.anchors[other]]==nr;
          };
          auto &stats=work[id].stats;
          if(!plan.safe[slot]||!((s>0&&usable(s-1))||(s+1<na&&usable(s+1)))){
            stats[CONT_PRESCREEN_SKIPPED_ROOTS]+=std::max(0,nr);
            return;
          }
          const auto &model=models[i];
          const double omega=md::two_pi<double>()/p[f],*roots=plan.roots.data()+slot*K;
          prepare_trace(model,omega,work[id]);
#if MD_CPU_ANCHOR_COEFFICIENTS
          AnchorStencil stencil{work[id].medium,share_anchor_coefficients_ ? &anchor_buffers[id] : nullptr};
          stencil.central.refinement=1;
#endif
          plan.differentiated[slot]=1;
          bool missing_slope=false;
          for(int j=0;j<nr;++j){
            double lo,hi;unsigned flag;
            group_window(roots,nr,j,bounds.data()[2*i],bounds.data()[2*i+1],policy_.close_root_rtol,lo,hi,flag);
            const auto g=
#if MD_CPU_ANCHOR_COEFFICIENTS
                stencil.buffers && nr>1 ? md::group_from_stencil(stencil,omega,roots[j],lo,hi,group_rtol) :
#endif
                md::prepared_group_velocity(work[id].medium,omega,roots[j],lo,hi,group_rtol);
            ++stats[CONT_DERIVATIVE_ROOTS];stats[CONT_DERIVATIVE_EVALS]+=g.evaluations;
            stats[CONT_EVALS]+=g.evaluations;
            if(!g.flags)plan.slopes[slot*K+j]=g.slope;
            missing_slope|=g.flags!=0 || !std::isfinite(g.slope);
            if(compute_group&&j<modes){
              const size_t cell=(static_cast<size_t>(i)*modes+j)*nf+f;
              group_data[cell]=g.velocity;group_flag_data[cell]=g.flags;
            }
            // Prediction always stops at the first unavailable tangent. Earlier
            // crossings still produce their original review flags. Remaining
            // requested group velocities are independent of tangent eligibility.
            if(missing_slope&&(!compute_group||j+1>=modes)){
              stats[CONT_PRESCREEN_SKIPPED_ROOTS]+=nr-j-1;
              break;
            }
          }
        });
        if(profile){slope_s=seconds(phase_start);phase_start=Clock::now();}
        pool.run(static_cast<size_t>(B)*nt,[&](size_t target,int id){
          const int i=target/nt,f=plan.targets[target%nt],s=plan.left_slot[f];
          const size_t t=static_cast<size_t>(i)*nf+f,slot=static_cast<size_t>(i)*na+s;
          const size_t left=static_cast<size_t>(i)*nf+plan.anchors[s],right=static_cast<size_t>(i)*nf+plan.anchors[s+1];
          const auto &model=models[i];auto &w=work[id];
          const double lo=bounds.data()[2*i],hi=bounds.data()[2*i+1];
          if(hi<=lo||!model.sh_guide){solve_global(t,id);return;}
          const int nr=counts_data[left];
          unsigned flags=(flags_data[left]|flags_data[right])&4096u?md::P_SOURCE_UNCERTAIN:0u;
          unsigned reason=0;
          if(nr<=0||nr>K||counts_data[right]!=nr)reason=md::P_ROOT_COUNT;
          else if(!plan.safe[slot]||!plan.safe[slot+1])reason=md::P_ANCHOR_UNSAFE;
          else{
            const double dl=md::continuation_log_step(p[f],p[plan.anchors[s]]);
            const double dr=md::continuation_log_step(p[f],p[plan.anchors[s+1]]);
            w.previous.resize(nr);w.roots.resize(nr);
            reason=md::continuation_predict(plan.roots.data()+slot*K,plan.roots.data()+(slot+1)*K,
                      plan.slopes.data()+slot*K,plan.slopes.data()+(slot+1)*K,nr,dl,dr,lo,hi,tol,
                      w.previous.data(),w.roots.data());
            if(!reason){
              ++w.stats[CONT_CANDIDATES];
              const double omega=md::two_pi<double>()/p[f],seeds[]={model.seed,model.water_seed};
              prepare_trace(model,omega,w);
              w.coarse.resize(nr);w.guarded.resize(nr);
              const auto start=profile?Clock::now():Clock::time_point{};
              auto &evals=w.stats[CONT_EVALS];
              const auto before=evals;
              reason=md::continuation_windows(w.medium,omega,dl,dr,lo,hi,w.previous.data(),w.roots.data(),
                         nr,tol,love_phase_,accept,policy_.close_root_rtol,w.coarse.data(),w.guarded.data(),evals,w.edges.data(),
                         profile?&w.stats[CONT_WINDOW_REFINEMENTS]:nullptr);
              w.stats[CONT_WINDOW_EVALS]+=evals-before;
              if(profile)w.window_s+=seconds(start);
              if(!reason){
                const auto gap_start=profile?Clock::now():Clock::time_point{};
                const auto before_gaps=evals;
                flags|=md::P_AUDIT;
                reason=md::continuation_gaps(w.medium,omega,lo,hi,w.coarse.data(),w.guarded.data(),nr,K,
                           model.tx.data(),model.tn.data(),static_cast<int>(model.tx.size()),seeds,
                           model.audit_probes.data(),static_cast<int>(model.audit_probes.size()),evals,w.edges.data(),
                           profile?&w.stats[CONT_GAP_INTERVALS]:nullptr,
                           model.tn.size()>model.tx.size()?model.tn.data()+model.tx.size():nullptr,
                           profile?&w.stats[CONT_DENSITY_INVERSIONS]:nullptr,
                           profile?&w.stats[CONT_DENSITY_REUSED]:nullptr);
                w.stats[CONT_GAP_EVALS]+=evals-before_gaps;
                if(profile)w.gap_s+=seconds(gap_start);
              }else if(reason&md::P_AUDIT_FAILED)flags|=md::P_AUDIT;
              if(reason&md::P_AUDIT_FAILED)++w.stats[CONT_AUDIT_FAILED];
            }
          }
          if(reason){
            pred_flags[t]=flags|reason|md::P_FALLBACK;++w.stats[CONT_FALLBACKS];
            solve_global(t,id);
            return;
          }
          pred_flags[t]=flags|md::P_ACCEPTED;++w.stats[CONT_ACCEPTED];
          unsigned word=2048u|md::CONTINUATION_APPROXIMATE;
          for(int j=0;j<modes;++j){
            const size_t cell=(static_cast<size_t>(i)*modes+j)*nf+f;
            const double c=j<nr?w.roots[j]:NAN;
            velocity_data[cell]=c;
            if(j<nr){
              if(c>=.99*model.view.vs[L-1])word|=16;
              if(compute_group)group_window(w.roots.data(),nr,j,lo,hi,policy_.close_root_rtol,
                                          group_lower[cell],group_upper[cell],group_flag_data[cell]);
            }
          }
          if(word&16)++w.stats[7];
          flags_data[t]=word;levels_data[t]=12;counts_data[t]=nr;
        });
        if(profile)target_s=seconds(phase_start);
      }
      if(profile)solve_s=seconds(stage_start);
      if(compute_group){
        if(profile)stage_start=Clock::now();
        pool.run(static_cast<size_t>(B)*nf,[&](size_t t,int id){
          const int model=t/nf,f=t%nf;const size_t off=static_cast<size_t>(model)*modes*nf+f;
          const double omega=md::two_pi<double>()/periods.data()[f];
          for(int mode=0;mode<modes;++mode){
            const size_t cell=off+static_cast<size_t>(mode)*nf;
            const double c=velocity_data[cell];
            if(continuing&&pred_flags[t]==md::P_ANCHOR){
              const size_t slot=static_cast<size_t>(model)*plan.anchors.size()+plan.left_slot[f];
              if(plan.differentiated[slot]&&mode<counts_data[t]){
                ++work[id].stats[GROUP_REUSED];if(group_flag_data[cell])++group_invalid[id];continue;
              }
            }
            md::GroupResult g;
            if(!std::isfinite(c))g.flags=md::GROUP_MISSING_ROOT;
            else if(group_flag_data[cell])g.flags=group_flag_data[cell];
            else g=md::group_velocity(models[model].view,omega,c,group_lower[cell],group_upper[cell],group_rtol,policy_.close_root_rtol);
            group_data[cell]=g.velocity;group_flag_data[cell]=g.flags;
            group_evaluations[id]+=g.evaluations;if(g.flags)++group_invalid[id];
          }
        });
        if(profile)group_s=seconds(stage_start);
      }
    }
    const int nstats=continuation?(profile?CPU_COUNTERS:CONT_WINDOW_REFINEMENTS):CONT_ANCHORS;
    py::dict stats;for(int j=0;j<nstats;++j){unsigned long long v=0;for(auto&w:work)v+=w.stats[j];stats[counter_names[j]]=v;}
    stats["threads"]=threads_;stats["strategy"]="qe_adaptive";
    stats["accuracy"]=md::accuracy_name(policy_.accuracy);
    if(policy_.accuracy==md::Accuracy::Auto){
      unsigned long long relaxed=0;
      for(const auto &w:work)relaxed+=w.auto_relaxed_leaves;
      stats["auto_relaxed_leaves"]=relaxed;
    }
    unsigned long long graded=0,retries=0,conflicts=0;
    for(const auto &w:work){graded+=w.graded_searches;retries+=w.graded_retries;conflicts+=w.graded_conflicts;}
    stats["graded_shape_searches"]=graded;stats["graded_shape_full_retries"]=retries;
    stats["graded_shape_conflicts"]=conflicts;
    stats["period_threshold"]=policy_.period_threshold;
    stats["sampling_capacity"]=CAP;
    stats["dense_tile"]=policy_.accuracy==md::Accuracy::High?policy_.cpu_dense_tile:64;
    unsigned long long reuse=0;for(auto &w:work)reuse+=w.refinement_cache_hits;
    stats["refinement_cache_hits"]=reuse;
    unsigned long long dense_reuse=0;for(auto &w:work)dense_reuse+=w.dense_cache_hits;
    stats["dense_cache_hits"]=dense_reuse;
    unsigned long long group_ev=0,invalid=0;
    for(int id=0;id<threads_;++id){group_ev+=group_evaluations[id];invalid+=group_invalid[id];}
    stats["group_evaluations"]=group_ev;stats["group_invalid"]=invalid;
    if(continuation||compute_group)stats["evaluations"]=stats["evaluations"].cast<unsigned long long>()+group_ev+
                                      (continuation?stats["continuation_evaluations"].cast<unsigned long long>():0);
    if(profile){py::dict timing;timing["model_prepare"]=prepare_s;timing["search_wall"]=solve_s;
      double sample=0.,inverse=0.,sort=0.,refine=0.,adaptive=0.,dense=0.;unsigned long long hits=0,misses=0;
      for(auto &w:work){sample+=w.sample_s;inverse+=w.inverse_s;sort+=w.sort_s;refine+=w.refine_s;adaptive+=w.adaptive_s;dense+=w.dense_s;hits+=w.cache_hits;misses+=w.cache_misses;}
      timing["sample_evaluation_worker"]=sample;timing["density_inverse_worker"]=inverse;timing["sort_merge_worker"]=sort;timing["refinement_worker"]=refine;timing["adaptive_worker"]=adaptive;timing["dense_worker"]=dense;if(compute_group)timing["group_velocity"]=group_s;
      if(continuing){
        timing["continuation_anchor_search"]=anchor_s;timing["continuation_derivatives"]=slope_s;
        timing["continuation_targets_including_fallback"]=target_s;
        double windows=0.,gaps=0.;
        for(const auto &w:work){windows+=w.window_s;gaps+=w.gap_s;}
        timing["continuation_windows_worker"]=windows;
        timing["continuation_gaps_worker"]=gaps;
      }
      stats["timings_s"]=timing;stats["cache_hits"]=hits;stats["cache_misses"]=misses;}
    py::dict extras;
    extras["group_velocity"]=compute_group?py::object(group_output):py::none();
    extras["group_velocity_flags"]=compute_group?py::object(group_flags):py::none();
    extras["prediction_flags"]=continuation?py::object(prediction):py::none();
    return py::make_tuple(output,flags,stats,levels,counts,extras);
  }
};

void bind_review_groups(py::module_ &m);
void bind_eigenfunctions(py::module_ &);
void bind_phase_kernels(py::module_ &);
PYBIND11_MODULE(_cpu,m){
  bind_review_groups(m);
  bind_eigenfunctions(m);
  bind_phase_kernels(m);
  m.attr("ANCHOR_COEFFICIENT_BYTES_PER_LAYER")=MD_CPU_ANCHOR_COEFFICIENTS ? 7*6*sizeof(double) : 0;
  m.attr("ABI_VERSION")=11;m.attr("VERSION")="0.6.0.dev4";
  m.attr("SUPPORTS_CANONICAL_LOWER")=true;
  m.attr("SUPPORTS_AUTO_ACCURACY")=true;
  m.def("continuity_screen",&continuity_screen<float>,py::arg("periods").noconvert(),
        py::arg("phase").noconvert(),py::arg("prediction"),py::arg("bilateral"));
  m.def("continuity_screen",&continuity_screen<double>,py::arg("periods").noconvert(),
        py::arg("phase").noconvert(),py::arg("prediction"),py::arg("bilateral"));
  m.attr("SUPPORTS_CONTINUATION")=true;
  py::class_<CpuSolver>(m,"CpuSolver").def(py::init<int,int,double,double,bool,double,int,int,int>(),py::arg("threads"),py::arg("accuracy")=0,py::arg("period_threshold")=0.,py::arg("close_root_rtol")=.005,py::arg("shape")=false,py::arg("sampling_rtol")=.001,py::arg("secular")=0,py::arg("refinement")=1,py::arg("love_phase")=1).def("use_anchor_coefficients",&CpuSolver::use_anchor_coefficients).def("run",&CpuSolver::run,py::arg("thickness"),py::arg("vp"),py::arg("vs"),py::arg("rho"),py::arg("periods"),py::arg("bounds"),py::arg("nmodes"),py::arg("wave"),py::arg("automatic"),py::arg("tol"),py::arg("accept"),py::arg("profile")=false,py::arg("group_velocity")=false,py::arg("group_rtol")=.001,py::arg("canonical_lower")=false,py::arg("continuation")=false,py::arg("anchor_stride")=4);
  m.def("graded_profiles",[](Array h, Array vp, Array vs, Array rho,double shortest_period){
    if(h.ndim()!=2||vp.ndim()!=2||vs.ndim()!=2||rho.ndim()!=2||
       h.shape(0)!=vp.shape(0)||vp.shape(0)!=vs.shape(0)||vp.shape(0)!=rho.shape(0)||
       h.shape(1)!=vp.shape(1)||vp.shape(1)!=vs.shape(1)||vp.shape(1)!=rho.shape(1))throw py::value_error("model shapes differ");
    int layers=vp.shape(1);
    if(!vp.shape(0)||layers<32)return false;
    for(py::ssize_t i=0;i<vp.shape(0);++i)
      if(!graded_profile(h.data(i,0),vp.data(i,0),vs.data(i,0),rho.data(i,0),layers,shortest_period))return false;
    return true;
  });
  m.def("bounds",[](Array h,Array vp,Array vs,Array rho,int wave,py::object low,py::object high){
    int B=h.shape(0),L=h.shape(1);py::array_t<double> result({B,2});
    const bool auto_low=low.is_none(),auto_hi=high.is_none();double given_low=auto_low?0.:low.cast<double>(),given_hi=auto_hi?0.:high.cast<double>();
    py::gil_scoped_release release;
    for(int i=0;i<B;++i){size_t p=static_cast<size_t>(i)*L;md::Medium v{h.data()+p,vp.data()+p,vs.data()+p,rho.data()+p,nullptr,nullptr,L,wave};
      result.mutable_data()[2*i]=auto_low?md::automatic_lower(v):given_low;
      result.mutable_data()[2*i+1]=std::fmin(auto_hi?vs.data()[p+L-1]:given_hi,std::nextafter(vs.data()[p+L-1],0.));
    }
    return result;
  });
  m.def("secular",[](Array h,Array vp,Array vs,Array rho,double period,Array velocity,int wave,int method){
    const int L=static_cast<int>(h.size());
    std::vector<double> irho,irho2;
    if(method==1){irho.resize(L);irho2.resize(L);for(int j=0;j<L;++j){irho[j]=1./rho.data()[j];irho2[j]=irho[j]*irho[j];}}
    py::array_t<double> out(velocity.size());
    md::Medium v{h.data(),vp.data(),vs.data(),rho.data(),nullptr,nullptr,L,wave,nullptr,nullptr,nullptr,
                 method==1?irho.data():nullptr,method==1?irho2.data():nullptr,method};
    py::gil_scoped_release release;for(py::ssize_t j=0;j<velocity.size();++j)out.mutable_data()[j]=md::evaluate(v,md::two_pi<double>()/period,velocity.data()[j]);return out;
  },py::arg("thickness"),py::arg("vp"),py::arg("vs"),py::arg("rho"),py::arg("period"),py::arg("velocity"),py::arg("wave"),py::arg("method")=0);
  m.def("secular_shape",[](Array h,Array vp,Array vs,Array rho,double period,Array velocity,int wave,int method){
    const int L=static_cast<int>(h.size());
    std::vector<double> irho,irho2;
    if(method==1){irho.resize(L);irho2.resize(L);for(int j=0;j<L;++j){irho[j]=1./rho.data()[j];irho2[j]=irho[j]*irho[j];}}
    py::array_t<double> out(velocity.size()),feature(velocity.size());
    md::Medium v{h.data(),vp.data(),vs.data(),rho.data(),nullptr,nullptr,L,wave,nullptr,nullptr,nullptr,
                 method==1?irho.data():nullptr,method==1?irho2.data():nullptr,method};
    {py::gil_scoped_release release;for(py::ssize_t j=0;j<velocity.size();++j){const auto s=md::shape_evaluate(v,md::two_pi<double>()/period,velocity.data()[j]);out.mutable_data()[j]=s.f;feature.mutable_data()[j]=s.g;}}
    return py::make_tuple(out,feature);
  },py::arg("thickness"),py::arg("vp"),py::arg("vs"),py::arg("rho"),py::arg("period"),py::arg("velocity"),py::arg("wave"),py::arg("method")=0);
  m.def("md_dunkin_point",[](Array h,Array vp,Array vs,Array rho,int L,double period,double c,int normalize){if(L<1||h.size()!=L||vp.size()!=L||vs.size()!=L||rho.size()!=L||!(period>0)||!(c>0))throw py::value_error("invalid point geometry");return md_dunkin_point(h.data(),vp.data(),vs.data(),rho.data(),L,period,c,normalize);});
  m.def("probe_grid",[](Array h,Array vp,Array vs,Array rho,Array periods,double lo,double hi,int nc,bool normalize,bool fp32){
    int L=h.size();if(h.ndim()!=1||L<1||L>256||vp.size()!=L||vs.size()!=L||rho.size()!=L||periods.ndim()!=1||periods.size()<1||nc<1||hi<lo||!(lo>0)||(fp32&&L>64))throw py::value_error("invalid probe geometry");
    for(int j=0;j<L;++j)if(vs.data()[j]<=0.)throw py::value_error("raw precision/normalization probe supports solid models only");
    py::array_t<double> out({periods.size(),static_cast<py::ssize_t>(nc)});py::gil_scoped_release release;
    auto fn=fp32?md_dunkin_grid_f32:md_dunkin_grid;fn(h.data(),vp.data(),vs.data(),rho.data(),L,periods.size(),periods.data(),nc,lo,hi,normalize,out.mutable_data());return out;
  });
}
