#include "common/phase_kernel_bindings.hpp"
#include <atomic>
#include <thread>

namespace {
using namespace md::sensitivity;

void cpu_kernels(const Batch &b,int,int requested_threads) {
  const size_t per_worker=b.layers*sizeof(State);
  if(b.workspace<per_worker)
    throw std::bad_alloc();
  const size_t workers=std::min({size_t(requested_threads),b.roots(),b.workspace/per_worker});
  const size_t n=b.sh_vp_only() ? 0 : workers*b.layers;
  std::vector<State> scratch(n);
  // Preserve the original worker count and recompute the scale at tight budgets.
  std::vector<double> norms(n<=b.workspace/(sizeof(State)+sizeof(double)) ? n : 0);
  std::vector<std::thread> pool;
  pool.reserve(workers-1);
  std::atomic<size_t> next{0};
  auto work=[&](size_t worker){
    for(size_t i=next.fetch_add(1);i<b.roots();i=next.fetch_add(1)) {
      const size_t offset=b.model(i)*b.layers;
      Inputs m{b.models[0]+offset,b.models[1]+offset,b.models[2]+offset,b.models[3]+offset,b.layers,b.wave};
      const Root r=b.root(i);
      const size_t pos=i*b.output_stride();
      compute(m,r.period,r.c,r.previous,r.next,r.low,r.high,b.close,b.params.ids,b.params.count,
              scratch.empty() ? nullptr : scratch.data()+worker*b.layers,
              norms.empty() ? nullptr : norms.data()+worker*b.layers,b.values+pos,b.flags+pos);
    }
  };
  try {
    for(size_t j=1;j<workers;++j) pool.emplace_back(work,j);
    work(0);
  } catch(...) {
    next=b.roots();
    for(auto &thread:pool) thread.join();
    throw;
  }
  for(auto &thread:pool) thread.join();
}
}
void bind_phase_kernels(pybind11::module_ &m) {register_kernels(m,cpu_kernels);}
