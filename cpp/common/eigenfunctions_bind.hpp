// Host-side array ownership, layer compaction and workspace bounds shared by
// both native backends. An evaluator owns one model's reusable scratch.
#pragma once
#include "common/eigenfunctions.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace md::ef {
namespace py = pybind11;
using Array=py::array_t<double,py::array::c_style|py::array::forcecast>;
struct Out {
  double *component[4];
  uint8_t *flags;
  int32_t *order;
  double *overlap;
};

template<class Engine>
void run(Model m,const double *raw,int nl,const double *depths,int d,const double *period,
         const double *phase,int k,int t,bool identify,int device,size_t budget,Out out) {
  const size_t nu=m.unknowns();
  // Only two consecutive periods need to remain available for matching.
  const size_t history=identify ? 2*size_t(k)*nu*sizeof(double) : 0;
  const size_t fixed=history+m.n*sizeof(Layer)+(4*size_t(nl)+d)*sizeof(double);
  const size_t per=(nu*stride+2*nu)*sizeof(double)+size_t(d)*sizeof(State)*2+96;
  if(budget<=fixed || budget-fixed<per) throw std::bad_alloc();
  const int tile=static_cast<int>(std::min<size_t>(k,(budget-fixed)/per));
  const size_t capacity=size_t(tile)*nu;
  // Keep the original tile size even when the extra map would exceed the
  // budget. The direct lookup remains available for a minimal-workspace run.
  const size_t map_bytes=size_t(d)*sizeof(SamplePosition);
  const bool indexed=d>0 && m.n>1 && map_bytes<=budget-fixed-size_t(tile)*per &&
                     Engine::reuse_depths(m,d,size_t(k)*t);
  Engine engine(m,raw,nl,depths,d,tile,device,indexed);
  std::vector<double> now(identify ? k*nu : capacity), prev(identify ? k*nu : 0);
  std::vector<double> roots(k), prev_roots(identify ? k : 0);
  std::vector<State> values(size_t(tile)*d);
  std::vector<int> flags(tile),order(tile),current_flags(k),previous_flags(identify ? k : 0);
  std::vector<double> scores(tile);
  for(int f=0;f<t;++f) {
    for(int j=0;j<k;++j) roots[j]=phase[size_t(j)*t+f];
    for(int s=0;s<k;s+=tile) {
      const int count=std::min(k-s,tile);
      double *v=now.data()+(identify ? size_t(s)*nu : 0);
      engine.traces(count,period[f],roots.data()+s,identify,v,values.data(),flags.data(),order.data());
      for(int i=0;i<count;++i) {
        const size_t slot=size_t(s+i)*t+f;
        current_flags[s+i]=flags[i];
        out.flags[slot]=static_cast<uint8_t>(flags[i]);
        if(identify) out.order[slot]=order[i];
        for(int z=0;z<d;++z) {
          const State b=values[size_t(i)*d+z];
          for(int j=0;j<(m.wave ? 2 : 4);++j)
            out.component[j][slot*d+z]=m.wave && j==1 ? b.t : part(b,j);
        }
      }
    }
    if(identify && f) {
      for(int i=0;i<k;++i) for(int j=0;j<k;j+=tile) {
        const int count=std::min(k-j,tile);
        if(previous_flags[i])
          std::fill_n(scores.data(),count,NAN);
        else
          engine.scores(count,period[f-1],prev_roots[i],prev.data()+size_t(i)*nu,
                        period[f],roots.data()+j,now.data()+size_t(j)*nu,
                        current_flags.data()+j,scores.data());
        std::copy_n(scores.data(),count,out.overlap+(size_t(f-1)*k+i)*k+j);
      }
    }
    if(identify) { now.swap(prev); roots.swap(prev_roots); current_flags.swap(previous_flags); }
  }
}

template<class Engine>
void bind(py::module_ &module) {
  module.def("eigenfunctions",[](Array h,Array vp,Array vs,Array rho,Array periods,
                               Array phase,Array depths,int wave,bool identify,int device,
                               size_t workspace_bytes,bool emit_fields) {
    if(h.ndim()!=2 || vp.ndim()!=2 || vs.ndim()!=2 || rho.ndim()!=2 ||
       phase.ndim()!=3 || periods.ndim()!=1 || depths.ndim()!=1 ||
       (wave!=0 && wave!=1)) throw py::value_error("invalid eigenfunction arrays or wave");
    const auto b=h.shape(0), l=h.shape(1), k=phase.shape(1), t=phase.shape(2);
    const auto d=emit_fields ? (depths.size() ? depths.size() : l) : 0;
    if(b<1 || l<1 || l>256 || k<1 || k>256 || t<1 || d>INT32_MAX || t>INT32_MAX ||
       phase.shape(0)!=b || periods.size()!=t ||
       vp.shape(0)!=b || vs.shape(0)!=b || rho.shape(0)!=b ||
       vp.shape(1)!=l || vs.shape(1)!=l || rho.shape(1)!=l)
      throw py::value_error("inconsistent eigenfunction dimensions");
    for(auto i=0;i<t;++i) if(!(periods.data()[i]>0) || !finite(periods.data()[i]))
      throw py::value_error("periods must be finite and positive");
    for(auto i=0;i<depths.size();++i) if(!(depths.data()[i]>=0) || !finite(depths.data()[i]))
      throw py::value_error("depths must be finite and nonnegative");
    py::dict result;
    Out all{};
    const char *names[4]={"ur","uz","tr","tz"};
    if(wave) { names[0]="ut"; names[1]="tt"; }
    for(int n=0;emit_fields && n<(wave ? 2 : 4);++n) {
      py::array_t<double> arr({b,k,t,d});
      all.component[n]=arr.mutable_data();
      result[names[n]]=arr;
    }
    py::array_t<uint8_t> flags({b,k,t});
    all.flags=flags.mutable_data(); result["flags"]=flags;
    if(identify) {
      py::array_t<int32_t> order({b,k,t});
      py::array_t<double> overlap({b,t-1,k,k});
      all.order=order.mutable_data(); all.overlap=overlap.mutable_data();
      result["order"]=order; result["overlap"]=overlap;
    }
    {
      py::gil_scoped_release unlock;
      for(py::ssize_t row=0;row<b;++row) {
        std::vector<Layer> layers;
        std::vector<double> tops(l),raw(4*l);
        const double *fields[]={h.data(row,0),vp.data(row,0),vs.data(row,0),rho.data(row,0)};
        for(int j=0;j<4;++j) std::copy_n(fields[j],l,raw.data()+j*l);
        double z=0;
        int offset=0;
        for(int j=0;j<l;++j) {
          const double thickness=fields[0][j], alpha=fields[1][j], beta=fields[2][j], density=fields[3][j];
          const bool last=j==l-1,fluid=beta==0;
          if(!finite(thickness) || thickness<0 || !finite(alpha) || !(alpha>0) ||
             !finite(beta) || beta<0 || !finite(density) || !(density>0) ||
             (fluid && (j!=0 || last))) throw std::invalid_argument("invalid eigenfunction model");
          tops[j]=z;
          if(!last && thickness==0) continue;
          const int count=wave ? (fluid ? 0 : last ? 1 : 2) : (last ? 2 : fluid ? 2 : 4);
          layers.push_back({z,last ? 0. : thickness,alpha,beta,density,offset,count});
          offset+=count; if(!last) z+=thickness;
        }
        Model model{layers.data(),static_cast<int>(layers.size()),wave};
        Out out=all;
        if(emit_fields) for(int i=0;i<(wave ? 2 : 4);++i) out.component[i]+=row*k*t*d;
        out.flags+=row*k*t;
        if(identify) {out.order+=row*k*t; if(t>1) out.overlap+=row*(t-1)*k*k;}
        run<Engine>(model,raw.data(),int(l),depths.size()?depths.data():tops.data(),int(d),
                    periods.data(),phase.data(row,0,0),int(k),int(t),identify,device,workspace_bytes,out);
      }
    }
    return result;
  },py::arg("h"),py::arg("vp"),py::arg("vs"),py::arg("rho"),py::arg("periods"),
    py::arg("phase"),py::arg("depths"),py::arg("wave"),py::arg("identify"),
    py::arg("device"),py::arg("workspace_bytes"),py::arg("emit_fields")=true);
}
} // namespace md::ef
