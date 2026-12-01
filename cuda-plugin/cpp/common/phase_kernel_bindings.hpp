// Host-side batching and shape checks shared by the CPU and CUDA bindings.
#pragma once
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <vector>
#include "common/phase_kernels.hpp"

namespace md {
namespace sensitivity {
using Doubles=pybind11::array_t<double,pybind11::array::c_style|pybind11::array::forcecast>;

struct Parameters { int count,ids[4]; };
struct Root { double period,c,previous,next,low,high; };
struct Batch {
  const double *models[4],*periods,*phase,*bounds;
  int layers,wave;
  size_t modes,times,models_count,workspace;
  double close;
  Parameters params;
  double *values;
  uint8_t *flags;
  size_t roots() const { return models_count*modes*times; }
  size_t model(size_t index) const { return index/(modes*times); }
  bool sh_vp_only() const { return wave && params.count==1 && params.ids[0]==1; }
  size_t output_stride() const { return size_t(params.count)*layers; }
  Root root(size_t i) const {
    const size_t b=model(i),mode=i/times%modes;
    return {periods[i%times],phase[i],mode?phase[i-times]:NAN,
            mode+1<modes?phase[i+times]:NAN,bounds[2*b],bounds[2*b+1]};
  }
};

template<class Evaluate>
void register_kernels(pybind11::module_ &module,Evaluate evaluate) {
  namespace py=pybind11;
  module.def("phase_kernels",[evaluate](Doubles h,Doubles vp,Doubles vs,Doubles rho,
                  Doubles periods,Doubles phase,Doubles bounds,int wave,
                  const std::vector<int> &ids,double close_rtol,int device,size_t workspace,int threads){
    if(h.ndim()!=2||h.shape(0)<1||h.shape(1)<1||h.shape(1)>INT_MAX/4)
      throw py::value_error("expected a nonempty [B,L] model");
    const auto B=h.shape(0),L=h.shape(1);
    for(const auto *a:{&vp,&vs,&rho})
      if(a->ndim()!=2||a->shape(0)!=B||a->shape(1)!=L) throw py::value_error("model shapes differ");
    if(periods.ndim()!=1||periods.size()<1||phase.ndim()!=3||phase.shape(0)!=B||
       phase.shape(2)!=periods.size()||phase.shape(1)<1||bounds.ndim()!=2||
       bounds.shape(0)!=B||bounds.shape(1)!=2) throw py::value_error("invalid root or bound shape");
    if((wave!=0&&wave!=1)||!std::isfinite(close_rtol)||close_rtol<0.||
       ids.empty()||ids.size()>4||threads<1||threads>256) throw py::value_error("invalid phase kernel options");
    Parameters params{}; params.count=static_cast<int>(ids.size());
    int used=0;
    for(int i=0;i<params.count;++i) {
      const int p=ids[i];
      if(p<0||p>3||(used&(1<<p))) throw py::value_error("invalid or duplicate kernel parameter");
      used|=1<<p; params.ids[i]=p;
    }
    const std::vector<py::ssize_t> shape={B,phase.shape(1),periods.size(),params.count,L};
    py::array_t<double> values(shape);py::array_t<uint8_t> flags(shape);
    Batch batch={{h.data(),vp.data(),vs.data(),rho.data()},periods.data(),phase.data(),bounds.data(),
                 int(L),wave,size_t(phase.shape(1)),size_t(periods.size()),size_t(B),workspace,
                 close_rtol,params,values.mutable_data(),flags.mutable_data()};
    {py::gil_scoped_release release;evaluate(batch,device,threads);}
    return py::make_tuple(values,flags);
  },py::arg("thickness"),py::arg("vp"),py::arg("vs"),py::arg("rho"),py::arg("periods"),
    py::arg("phase"),py::arg("bounds"),py::arg("wave"),py::arg("parameter_ids"),
    py::arg("close_rtol"),py::arg("device"),py::arg("workspace_bytes"),py::arg("threads")=8);
}
} // namespace sensitivity
} // namespace md
