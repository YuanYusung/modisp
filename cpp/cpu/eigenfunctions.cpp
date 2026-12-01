#include "common/eigenfunctions_bind.hpp"

namespace {
using namespace md::ef;
class CpuFields {
  Model model;
  const double *layers, *depth;
  std::vector<SamplePosition> positions;
  int nl, nd;
  std::vector<double> qr;
public:
  static bool reuse_depths(Model,int,size_t roots) {return roots>1;}
  CpuFields(Model m,const double *raw,int n,const double *z,int d,int,int,bool indexed):
    model(m),layers(raw),depth(z),nl(n),nd(d),qr(size_t(m.unknowns())*stride) {
    if(indexed) {
      positions.reserve(d);
      for(int j=0;j<d;++j) positions.push_back(locate(model,z[j]));
    }
  }
  void traces(int n,double period,const double *roots,bool identify,double *vectors,
              State *values,int *flags,int *order) {
    const double w=2*pi/period;
    for(int i=0;i<n;++i) {
      double *v=vectors+size_t(i)*model.unknowns();
      flags[i]=solve(model,period,roots[i],qr.data(),v,order[i],identify);
      if(identify && !flags[i])
        order[i]=verified_order(model,layers,nl,w,roots[i],order[i]);
      for(int d=0;d<nd;++d)
        values[size_t(i)*nd+d]=flags[i] ? State{NAN,NAN,NAN,NAN} :
          (!positions.empty() ? field(model,{w,w/roots[i]},v,positions[d].layer,positions[d].local)
                     : sample(model,{w,w/roots[i]},v,depth[d]));
    }
  }
  void scores(int n,double t1,double a,const double *x,double t2,const double *roots,
              const double *v,const int *flags,double *out) {
    for(int i=0;i<n;++i)
      out[i]=flags[i] ? NAN : overlap(model,t1,a,x,t2,roots[i],v+size_t(i)*model.unknowns());
  }
};
}
void bind_eigenfunctions(pybind11::module_ &m) {md::ef::bind<CpuFields>(m);}
