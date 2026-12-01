#include <cuda_runtime.h>
#include "common/eigenfunctions_bind.hpp"

namespace {
using namespace md::ef;
void checked(cudaError_t rc) {
  if(rc==cudaErrorMemoryAllocation) throw std::bad_alloc();
  if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
struct Device {
  int previous, selected;
  explicit Device(int id):selected(id) {
    checked(cudaGetDevice(&previous));
    if(previous!=selected) checked(cudaSetDevice(selected));
  }
  ~Device() { if(selected!=previous) cudaSetDevice(previous); }
};
template<class T> struct Buffer {
  T *p=nullptr;
  explicit Buffer(size_t n) { if(n) checked(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))); }
  ~Buffer() { if(p) cudaFree(p); }
  void upload(const T *from,size_t n) {
    if(n) checked(cudaMemcpy(p,from,n*sizeof(T),cudaMemcpyHostToDevice));
  }
  void download(T *to,size_t n) {
    if(n) checked(cudaMemcpy(to,p,n*sizeof(T),cudaMemcpyDeviceToHost));
  }
};

__global__ void solve_fields(Model m,const double *layers,int nl,int n,double period,
                             const double *roots,bool identify,double *qr,double *v,int *flags,int *order) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n) return;
  const size_t offset=size_t(i)*(m.layer[m.n-1].offset+m.layer[m.n-1].count);
  flags[i]=solve(m,period,roots[i],qr+offset*stride,v+offset,order[i],identify);
  if(identify && !flags[i])
    order[i]=verified_order(m,layers,nl,2*pi/period,roots[i],order[i]);
}
__global__ void locate_depths(Model m,const double *depths,int count,SamplePosition *positions) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<count) positions[i]=locate(m,depths[i]);
}
__global__ void sample_fields(Model m,int n,int d,double period,const double *roots,
                              const double *depth,const SamplePosition *positions,const double *v,const int *flags,State *values) {
  const size_t pos=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(pos>=size_t(n)*d) return;
  const int i=int(pos/d);
  const double w=2*pi/period;
  if(flags[i]) { values[pos]={NAN,NAN,NAN,NAN}; return; }
  const Root root{w,w/roots[i]};
  const double *coeffs=v+size_t(i)*m.unknowns();
  const int j=pos%d;
  values[pos]=positions ? field(m,root,coeffs,positions[j].layer,positions[j].local)
                        : sample(m,root,coeffs,depth[j]);
}
__global__ void overlap_fields(Model m,int n,double t1,double a,const double *x,double t2,
                               const double *roots,const double *v,const int *flags,double *out) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) out[i]=flags[i] ? NAN :
      overlap(m,t1,a,x,t2,roots[i],v+size_t(i)*m.unknowns());
}

class CudaFields {
  Device guard;
  size_t nu;
  int nl, nd;
  Buffer<Layer> layers;
  Model model;
  Buffer<double> raw,depth,roots,qr,v,previous,score;
  Buffer<SamplePosition> positions;
  Buffer<int> flags,order;
  Buffer<State> values;
public:
  // The extra lookup launch pays off on deep, densely sampled profiles.
  // Small profiles reuse layer data efficiently within each warp.
  static bool reuse_depths(Model m,int depths,size_t roots) {
    return m.n>=128 && depths>=32768 && roots>=16;
  }
  CudaFields(Model m,const double *data,int n,const double *z,int d,int tile,int id,bool indexed):
    guard(id), nu(m.unknowns()),nl(n),nd(d),layers(m.n),model{layers.p,m.n,m.wave},
    raw(4*n),depth(d),roots(tile),qr(size_t(tile)*nu*stride),v(size_t(tile)*nu),
    previous(nu),score(tile),positions(indexed ? d : 0),flags(tile),order(tile),values(size_t(tile)*d) {
    layers.upload(m.layer,m.n); raw.upload(data,4*n);
    depth.upload(z,d);
    if(indexed) {
      locate_depths<<<(size_t(d)+127)/128,128>>>(model,depth.p,d,positions.p);
      checked(cudaGetLastError());
    }
  }
  void traces(int n,double period,const double *c,bool identify,double *vectors,
              State *out,int *f,int *o) {
    roots.upload(c,n);
    solve_fields<<<(n+31)/32,32>>>(model,raw.p,nl,n,period,roots.p,identify,qr.p,v.p,flags.p,order.p);
    checked(cudaGetLastError());
    const size_t samples=size_t(n)*nd;
    if(samples) {
      sample_fields<<<(samples+127)/128,128>>>(model,n,nd,period,roots.p,depth.p,positions.p,v.p,flags.p,values.p);
      checked(cudaGetLastError());
    }
    if(identify) v.download(vectors,n*nu);
    values.download(out,samples); flags.download(f,n); order.download(o,n);
  }
  void scores(int n,double t1,double a,const double *x,double t2,const double *c,
              const double *y,const int *f,double *out) {
    roots.upload(c,n); previous.upload(x,nu); v.upload(y,n*nu); flags.upload(f,n);
    overlap_fields<<<(n+31)/32,32>>>(model,n,t1,a,previous.p,t2,roots.p,v.p,flags.p,score.p);
    checked(cudaGetLastError()); score.download(out,n);
  }
};
}
void bind_eigenfunctions(pybind11::module_ &m) {md::ef::bind<CudaFields>(m);}
