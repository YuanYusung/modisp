#include "common/review_groups.hpp"

void evaluate_review_groups(const double *data, size_t, md::ReviewTrace trace,
                            int modes, md::GroupResult *out) {
  for (int j=0; j<modes; ++j) out[j]=trace.group(data,j);
}

void evaluate_love_short_counts(const double *data,int rows,int layers,int *out) {
  for(int i=0;i<rows;++i)
    out[i]=md::review_love_count(data+static_cast<size_t>(i)*(3*layers+3),layers);
}

void bind_review_groups(pybind11::module_ &m) { register_review_groups(m); }
