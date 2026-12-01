#include <cuda_runtime.h>
#include "common/phase_kernel_bindings.hpp"

namespace {
using namespace md::sensitivity;
void checked(cudaError_t code) {
  if(code==cudaErrorMemoryAllocation) throw std::bad_alloc();
  if(code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
template<class T> struct DeviceBuffer {
  T *ptr=nullptr;
  explicit DeviceBuffer(size_t n) {if(n) checked(cudaMalloc(&ptr,n*sizeof(T)));}
  DeviceBuffer(const DeviceBuffer &)=delete;
  ~DeviceBuffer(){cudaFree(ptr);}
};
struct DeviceGuard {
  int previous,selected;
  explicit DeviceGuard(int device):selected(device) {
    checked(cudaGetDevice(&previous));
    if(previous!=selected) checked(cudaSetDevice(selected));
  }
  ~DeviceGuard(){if(previous!=selected)cudaSetDevice(previous);}
};

__global__ void differentiate(const double *models,size_t field_stride,const Root *roots,size_t start,
                              size_t traces_per_model,int nr,int L,int wave,double close,Parameters params,
                              State *scratch,double *norms,double *out,uint8_t *flags) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=nr) return;
  const size_t b=(start+i)/traces_per_model-start/traces_per_model;
  const double *h=models+b*L;
  Inputs m{h,h+field_stride,h+2*field_stride,h+3*field_stride,L,wave};
  const Root r=roots[i];
  const size_t index=size_t(i)*L;
  const size_t pos=index*params.count;
  compute(m,r.period,r.c,r.previous,r.next,r.low,r.high,close,params.ids,params.count,
          scratch ? scratch+index : nullptr,norms ? norms+index : nullptr,out+pos,flags+pos);
}

void cuda_kernels(const Batch &b,int device,int) {
  DeviceGuard current(device);
  const size_t mt=b.times*b.modes;
  // Allow a chunk to straddle a model boundary. All temporary device memory
  // including model uploads and chunked outputs is charged to workspace.
  auto model_slots=[&](size_t n){return std::min(b.models_count,1+(n+mt-2)/mt);};
  const size_t history=b.sh_vp_only() ? 0 : b.layers;
  const size_t per_root=sizeof(Root)+sizeof(State)*history+9*b.output_stride();
  auto bytes=[&](size_t n){return n*per_root+4*sizeof(double)*b.layers*model_slots(n);};
  if(bytes(1)>b.workspace)
    throw std::bad_alloc();
  size_t lo=1,hi=std::min(b.roots(),size_t(65536));
  while(lo<hi) {
    size_t mid=lo+(hi-lo+1)/2;
    if(bytes(mid)<=b.workspace) lo=mid;else hi=mid-1;
  }
  const size_t capacity=lo,field_stride=model_slots(capacity)*b.layers;
  DeviceBuffer<double> models(field_stride*4),output(capacity*b.output_stride());
  DeviceBuffer<uint8_t> flags(capacity*b.output_stride());
  DeviceBuffer<Root> roots(capacity);
  DeviceBuffer<State> scratch(capacity*history);
  const size_t cached=capacity*history;
  DeviceBuffer<double> norms(cached<=(b.workspace-bytes(capacity))/sizeof(double) ? cached : 0);
  std::vector<Root> host_roots(capacity);
  for(size_t begin=0;begin<b.roots();begin+=capacity) {
    const size_t n=std::min(capacity,b.roots()-begin),first=b.model(begin);
    const size_t model_count=b.model(begin+n-1)-first+1;
    for(size_t j=0;j<4;++j)
      checked(cudaMemcpy(models.ptr+j*field_stride,b.models[j]+first*b.layers,
                         model_count*b.layers*sizeof(double),cudaMemcpyHostToDevice));
    for(size_t i=0;i<n;++i) host_roots[i]=b.root(begin+i);
    checked(cudaMemcpy(roots.ptr,host_roots.data(),n*sizeof(Root),cudaMemcpyHostToDevice));
    differentiate<<<(n+31)/32,32>>>(models.ptr,field_stride,roots.ptr,begin,mt,int(n),b.layers,
                                     b.wave,b.close,b.params,scratch.ptr,norms.ptr,output.ptr,flags.ptr);
    checked(cudaGetLastError());
    const size_t count=n*b.output_stride(),pos=begin*b.output_stride();
    checked(cudaMemcpy(b.values+pos,output.ptr,count*sizeof(double),cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(b.flags+pos,flags.ptr,count*sizeof(uint8_t),cudaMemcpyDeviceToHost));
  }
}
}
void bind_phase_kernels(pybind11::module_ &m) {register_kernels(m,cuda_kernels);}
