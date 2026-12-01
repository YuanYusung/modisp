// Depth is positive down, with exp(i k x - i omega t). P-SV radial
// displacement and shear traction are i times their reported real amplitudes.
#pragma once
#include <cmath>
#include <cfloat>
#include <cstddef>
#include "common/mode_order.hpp"
#ifdef __CUDACC__
#define EF_HD __host__ __device__ inline
#else
#define EF_HD inline
#endif

namespace md::ef {
constexpr double pi = 3.14159265358979323846;
constexpr int band = 8;
constexpr int stride = 3*band+1;
enum Flag { missing=1, cutoff=2, boundary=4, integration=8 };

struct Layer {
  double top, h, vp, vs, rho;
  int offset, count;
};
struct Model {
  const Layer *layer;
  int n, wave;
  EF_HD int unknowns() const { return layer[n-1].offset+layer[n-1].count; }
};
struct Root { double w, k; };
struct State { double r,z,t,s; };
EF_HD bool finite(double x) { return x>=-DBL_MAX && x<=DBL_MAX; }
EF_HD double vertical(double w, double k, double speed) {
  const double body=w/speed;
  return (k-body)*(k+body);
}

// At either end of an evanescent finite layer the decaying basis is bounded.
// Close to a repeated vertical wavenumber the regular value/derivative pair
// tends continuously to (1,z/H), including at the critical velocity itself.
EF_HD void scalar(double q2, double h, double z, int j, bool half,
                  double &u, double &du) {
  const double r=sqrt(fabs(q2));
  if (half) {
    u=exp(-r*z); du=-r*u;
  } else if (q2>0 && r*h>.25) {
    u=exp(-r*(j ? h-z : z));
    du=(j ? r : -r)*u;
  } else if (r*h<1.e-7) {
    const double x2=q2*z*z;
    if (j) { u=(z/h)*(1+x2/6); du=(1+x2*.5)/h; }
    else { u=1+x2*.5; du=q2*z*(1+x2/6); }
  } else if (q2>=0) {
    if (j) { u=sinh(r*z)/(r*h); du=cosh(r*z)/h; }
    else { u=cosh(r*z); du=r*sinh(r*z); }
  } else {
    const double scale=r*h<1 ? r*h : 1.;
    if (j) { u=sin(r*z)/scale; du=r*cos(r*z)/scale; }
    else { u=cos(r*z); du=-r*sin(r*z); }
  }
}

EF_HD State basis(const Layer &l, Root p, int wave, bool half, int j, double z) {
  const bool sv=!wave && l.vs>0 && j>=(half ? 1 : 2);
  const double velocity=(sv || wave) ? l.vs : l.vp;
  double u,du;
  scalar(vertical(p.w,p.k,velocity),l.h,z,half ? 0 : j%2,half,u,du);
  const double mu=l.rho*l.vs*l.vs;
  if (wave) return {u,0,mu*du,0};
  const double d=du/p.k, a=2*mu*p.k-l.rho*p.w*(p.w/p.k);
  if (sv) return {-d,-u,-a*u,-2*mu*du};
  return {u,d,2*mu*du,a*u};
}
EF_HD State field(Model m, Root p, const double *v, int j, double z) {
  const Layer &l=m.layer[j];
  State s{};
  for(int n=0;n<l.count;++n) {
    const State b=basis(l,p,m.wave,j==m.n-1,n,z);
    const double a=v[l.offset+n];
    s.r+=a*b.r; s.z+=a*b.z; s.t+=a*b.t; s.s+=a*b.s;
  }
  return s;
}
EF_HD double part(State s,int c) {return c==0?s.r:c==1?s.z:c==2?s.t:s.s;}
EF_HD double &entry(double *a,int i,int j) {return a[i*stride+band+j-i];}

// On SM80 keep the original row-wise evaluation: sharing P-SV basis columns
// changes the rounding of normalized shear traction rows before banded QR.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
// A is the square boundary matching system. Each row touches at most two
// adjacent layers. Row equilibration also makes its residual dimensionless.
EF_HD void condition(Model m,Root p,double *a,int &row,int j,int jj,int comp,
                     const double *x,double &err) {
  double coeff[8];
  int index[8], num=0;
  for(int side=0;side<2;++side) {
    const int id=side ? jj : j;
    if(id<0) continue;
    const Layer &l=m.layer[id];
    const double z=side ? 0. : l.h;
    for(int i=0;i<l.count;++i) {
      index[num]=l.offset+i;
      coeff[num++]=(side ? 1. : -1.)*
        part(basis(l,p,m.wave,id==m.n-1,i,z),comp);
    }
  }
  double scale=0, residual=0;
  for(int i=0;i<num;++i) scale=fmax(scale,fabs(coeff[i]));
  if(!(scale>0) || !finite(scale)) { err=1.; ++row; return; }
  for(int i=0;i<num;++i) {
    const double value=coeff[i]/scale;
    if(a) entry(a,row,index[i])=value;
    if(x) residual+=value*x[index[i]];
  }
  err=fmax(err,fabs(residual)); ++row;
}
EF_HD double assemble(Model m,Root p,double *a,const double *v) {
  int row=0;
  double residual=0;
  const int first=m.layer[0].count ? 0 : 1;
  if(m.wave || m.layer[first].vs>0) condition(m,p,a,row,-1,first,2,v,residual);
  if(!m.wave) condition(m,p,a,row,-1,first,3,v,residual);
  for(int j=first;j<m.n-1;++j) {
    const bool fluid=m.layer[j].vs==0;
    if(!fluid) condition(m,p,a,row,j,j+1,0,v,residual);
    if(!m.wave) condition(m,p,a,row,j,j+1,1,v,residual);
    condition(m,p,a,row,fluid ? -1 : j,j+1,2,v,residual);
    if(!m.wave) condition(m,p,a,row,j,j+1,3,v,residual);
  }
  return row==m.unknowns() ? residual : 1.;
}

#else
// The four matching rows on a solid interface use the same displacement
// and traction columns. Offsets are contiguous in the compact layer model.
struct Interface {
  State columns[8];
  int offset, upper_count, count;
};

EF_HD Interface interface_columns(Model m,Root p,int upper,int lower) {
  Interface face;
  face.upper_count=upper<0 ? 0 : m.layer[upper].count;
  face.offset=m.layer[upper<0 ? lower : upper].offset;
  face.count=face.upper_count+m.layer[lower].count;
  for(int j=0;j<face.count;++j) {
    const bool below=j>=face.upper_count;
    const int id=below ? lower : upper;
    const Layer &l=m.layer[id];
    face.columns[j]=basis(l,p,m.wave,id==m.n-1,below ? j-face.upper_count : j,below ? 0. : l.h);
  }
  return face;
}

EF_HD void condition(const Interface &face,int first,int comp,double *a,int &row,
                     const double *x,double &err) {
  double coeff[8];
  double scale=0.,residual=0.;
  for(int i=first;i<face.count;++i) {
    coeff[i]=(i<face.upper_count ? -1. : 1.)*part(face.columns[i],comp);
    scale=fmax(scale,fabs(coeff[i]));
  }
  if(!(scale>0) || !finite(scale)) {err=1.; ++row; return;}
  for(int i=first;i<face.count;++i) {
    const double value=coeff[i]/scale;
    if(a) entry(a,row,face.offset+i)=value;
    if(x) residual+=value*x[face.offset+i];
  }
  err=fmax(err,fabs(residual)); ++row;
}

EF_HD double assemble(Model m,Root p,double *a,const double *v) {
  int row=0;
  double residual=0;
  const int first=m.layer[0].count ? 0 : 1;
  const auto surface=interface_columns(m,p,-1,first);
  if(m.wave || m.layer[first].vs>0) condition(surface,0,2,a,row,v,residual);
  if(!m.wave) condition(surface,0,3,a,row,v,residual);
  for(int j=first;j<m.n-1;++j) {
    const bool fluid=m.layer[j].vs==0;
    const auto face=interface_columns(m,p,j,j+1);
    if(!fluid) condition(face,0,0,a,row,v,residual);
    if(!m.wave) condition(face,0,1,a,row,v,residual);
    condition(face,fluid ? face.upper_count : 0,2,a,row,v,residual);
    if(!m.wave) condition(face,0,3,a,row,v,residual);
  }
  return row==m.unknowns() ? residual : 1.;
}

#endif

EF_HD bool normalize(double *v,int n) {
  double maxval=0;
  for(int i=0;i<n;++i) maxval=fmax(maxval,fabs(v[i]));
  if(!(maxval>0) || !finite(maxval)) return false;
  for(int i=0;i<n;++i) v[i]/=maxval;
  return true;
}

// Check physical matching as well as the equilibrated coefficient equations.
// Near-dependent P/SV potential columns can make the coefficients much larger
// than the displacement. In that regime coefficient residual alone is weak.
EF_HD double impedance(Layer l, double k) {
  const double speed=l.vs>0 ? l.vs : l.vp;
  return k*l.rho*speed*speed;
}
EF_HD double magnitude(State s, double stiffness) {
  return fmax(fmax(fabs(s.r),fabs(s.z)),fmax(fabs(s.t),fabs(s.s))/stiffness);
}
EF_HD bool physical_match(Model m, Root p, const double *v) {
  const int first=m.layer[0].count ? 0 : 1;
  State upper=field(m,p,v,first,0);
  const double top_stiffness=impedance(m.layer[first],p.k);
  double error=fmax(fabs(upper.t),fabs(upper.s))/top_stiffness;
  double amplitude=magnitude(upper,top_stiffness);
  for(int j=first;j<m.n-1;++j) {
    const Layer &l=m.layer[j], &next=m.layer[j+1];
    const double stiffness=fmax(impedance(l,p.k),impedance(next,p.k));
    upper=field(m,p,v,j,l.h);
    const State lower=field(m,p,v,j+1,0);
    amplitude=fmax(amplitude,fmax(magnitude(upper,stiffness),magnitude(lower,stiffness)));
    State jump{l.vs>0 ? upper.r-lower.r : 0.,upper.z-lower.z,upper.t-lower.t,upper.s-lower.s};
    error=fmax(error,magnitude(jump,stiffness));
  }
  return amplitude>0 && finite(amplitude) && finite(error) && error<=5.e-5*amplitude;
}

// Compute a right near-null vector with banded QR and inverse iteration on
// R'R. We never form normal equations, nor multiply growing propagators.
EF_HD bool coefficients(Model m, Root p, double *a, double *x) {
  const int n=m.unknowns(), sup=2*band;
  for(int i=0;i<n*stride;++i) a[i]=0.;
  if(assemble(m,p,a,nullptr)!=0) return false;
  for(int j=0;j<n;++j) {
    for(int i=(j+band<n ? j+band : n-1);i>j;--i) {
      const double below=entry(a,i,j);
      if(below==0.) continue;
      const double above=entry(a,i-1,j), radius=hypot(above,below);
      if(!finite(radius)) return false;
      const double c=above/radius,s=below/radius;
      entry(a,i-1,j)=radius; entry(a,i,j)=0.;
      for(int col=j+1;col<n && col<=j+sup;++col) {
        const double t=entry(a,i-1,col),b=entry(a,i,col);
        entry(a,i-1,col)=c*t+s*b;
        entry(a,i,col)=c*b-s*t;
      }
    }
  }
  for(int i=0;i<n;++i) {
    double &d=entry(a,i,i);
    if(fabs(d)<1.e-15) d=copysign(1.e-15,d);
    x[i]=cos((i+1)*1.267)+.37;
  }
  for(int pass=0;pass<3;++pass) {
    for(int i=0;i<n;++i) {
      double value=x[i];
      for(int j=i-sup>0?i-sup:0;j<i;++j) value-=entry(a,j,i)*x[j];
      x[i]=value/entry(a,i,i);
    }
    if(!normalize(x,n)) return false;
    for(int i=n-1;i>=0;--i) {
      double value=x[i];
      for(int j=i+1;j<n && j<=i+sup;++j) value-=entry(a,i,j)*x[j];
      x[i]=value/entry(a,i,i);
    }
    if(!normalize(x,n)) return false;
  }
  return assemble(m,p,nullptr,x)<3.e-5 && physical_match(m,p,x);
}

EF_HD double max_q(const Layer &l,Root p,int wave) {
  double q=wave ? 0 : fabs(vertical(p.w,p.k,l.vp));
  if(l.vs>0) q=fmax(q,fabs(vertical(p.w,p.k,l.vs)));
  return sqrt(q);
}
EF_HD double abscissa(int i) {
  return i==0 ? .18343464249564980494 : i==1 ? .52553240991632898582 :
         i==2 ? .79666647741362673959 : .96028985649753623168;
}
EF_HD double weight(int i) {
  return i==0 ? .36268378337836198297 : i==1 ? .31370664587788728734 :
         i==2 ? .22238103445337447054 : .10122853629037625915;
}
EF_HD void peak(State s,double &largest) {
  if(fabs(s.r)>fabs(largest)) largest=s.r;
  if(fabs(s.z)>fabs(largest)) largest=s.z;
}

// Eight-point Gauss integration in each resolved portion of a layer. The
// half-space integral is analytic, including both P/SV cross terms.
EF_HD double product(Model m,Root p,const double *v,Root q,const double *w,double &largest) {
  double total=0;
  for(int j=0;j<m.n-1;++j) {
    const Layer &l=m.layer[j];
    if(!l.count) continue;
    peak(field(m,p,v,j,0),largest);
    peak(field(m,p,v,j,l.h),largest);
    const double steps=ceil(l.h*(max_q(l,p,m.wave)+max_q(l,q,m.wave))/3.);
    if(!finite(steps) || steps>65536.) return NAN;
    const int n=steps>1 ? int(steps) : 1;
    const double dx=.5*l.h/n;
    double sum=0;
    for(int i=0;i<n;++i) for(int g=0;g<4;++g) for(int sign=-1;sign<=1;sign+=2) {
      const double z=dx*(2*i+1+sign*abscissa(g));
      const State u=field(m,p,v,j,z), b=(v==w ? u : field(m,q,w,j,z));
      peak(u,largest);
      sum+=weight(g)*(u.r*b.r+u.z*b.z);
    }
    total+=l.rho*dx*sum;
  }
  const Layer &l=m.layer[m.n-1];
  peak(field(m,p,v,m.n-1,0),largest);
  for(int i=0;i<l.count;++i) for(int j=0;j<l.count;++j) {
    const State u=basis(l,p,m.wave,true,i,0),b=basis(l,q,m.wave,true,j,0);
    const double ap=sqrt(vertical(p.w,p.k,m.wave || i ? l.vs : l.vp));
    const double aq=sqrt(vertical(q.w,q.k,m.wave || j ? l.vs : l.vp));
    total+=l.rho*v[l.offset+i]*w[l.offset+j]*(u.r*b.r+u.z*b.z)/(ap+aq);
  }
  return total;
}

// Count nodes inside each active solid SH layer (left endpoint excluded,
// right endpoint included). Oscillatory solutions can have many nodes inside
// one layer even if the two interfacial samples have the same sign.
EF_HD int love_order(Model m,Root p,const double *v) {
  int nodes=0;
  for(int j=0;j<m.n-1;++j) {
    const Layer &l=m.layer[j];
    if(!l.count) continue;
    const double q2=vertical(p.w,p.k,l.vs);
    const State a=field(m,p,v,j,0), b=field(m,p,v,j,l.h);
    if(q2<0 && sqrt(-q2)*l.h>1.e-7) {
      const double r=sqrt(-q2), mu=l.rho*l.vs*l.vs;
      const double phase=atan2(a.t/(mu*r),a.r);
      const double start=(-phase-.5*pi)/pi, span=r*l.h/pi;
      nodes+=int(floor(start+span)-floor(start));
    } else if ((a.r<0 && b.r>=0) || (a.r>0 && b.r<=0)) ++nodes;
  }
  return nodes;
}
EF_HD int solve(Model m,double period,double c,double *qr,double *v,int &order,bool identify) {
  order=-1;
  if(!finite(c) || !(c>0)) return missing;
  const double w=2*pi/period;
  Root p{w,w/c};
  const Layer &last=m.layer[m.n-1];
  if(!(c<last.vs) || (!m.wave && !(c<last.vp))) return cutoff;
  if(!coefficients(m,p,qr,v)) return boundary;
  double largest=0;
  const double mass=product(m,p,v,p,v,largest);
  if(!finite(mass) || !(mass>0) || largest==0) return integration;
  const double scale=copysign(1./sqrt(mass),largest);
  for(int i=0;i<m.unknowns();++i) v[i]*=scale;
  if(identify && m.wave) order=love_order(m,p,v);
  return 0;
}
EF_HD int verified_order(Model m,const double *layers,int nl,double w,double c,int nodes) {
  const double *vp=layers+nl,*vs=layers+2*nl,*rho=layers+3*nl;
  if(!m.wave) return md::rayleigh_mode_order(layers,vp,vs,rho,nl,w,c);
  const double angle=md::love_phase_values(layers,vs,rho,nl,w,c);
  // A traction-free SH root winds -n*pi from the decaying half-space.
  // The residual tolerance is in radians, independent of the modal index.
  return nodes>=0 && finite(angle) && fabs(angle+nodes*pi)<1.e-3 ? nodes : -1;
}
struct SamplePosition { int layer; double local; };

// At a discontinuity select the lower side of the interface, as in sample().
EF_HD SamplePosition locate(Model m,double depth) {
  int lower=0,upper=m.n;
  while(upper-lower>1) {
    const int mid=lower+(upper-lower)/2;
    if(depth>=m.layer[mid].top) lower=mid;
    else upper=mid;
  }
  return {lower,depth-m.layer[lower].top};
}

EF_HD State sample(Model m,Root p,const double *v,double depth) {
  int j=0;
  while(j<m.n-1 && depth>=m.layer[j+1].top) ++j;
  return field(m,p,v,j,depth-m.layer[j].top);
}
EF_HD double overlap(Model m,double t1,double a,const double *x,double t2,double b,const double *y) {
  const double wa=2*pi/t1, wb=2*pi/t2;
  double peak_value=0;
  const double inner=product(m,{wa,wa/a},x,{wb,wb/b},y,peak_value);
  if(!finite(inner) || fabs(inner)>1.000001) return NAN;
  return fmin(1.,inner*inner);
}
} // namespace md::ef
