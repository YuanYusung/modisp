// BSD-3-Clause. Implicit derivatives of the normalized Dunkin / SH recurrences.
#pragma once
#include "common/physics.hpp"
#include <cstdint>

namespace md {
namespace sensitivity {
enum Flag : uint8_t {
  missing_root=1, polish_failed=2, unstable=4, ill_conditioned=8,
  close_root=16, nonfinite=32, fixed_parameter=64
};
struct Layer { double p[4]; }; // h, Vp, Vs, density
struct State { double x[5]{}; };
struct Inputs {
  const double *h,*vp,*vs,*rho;
  int layers, wave;
  MD_HD Layer layer(int i) const { return {{h[i],vp[i],vs[i],rho[i]}}; }
};

MD_HD double dot(const State &a,const State &b,int n) {
  double sum=0.;
  for(int j=0;j<n;++j) sum+=a.x[j]*b.x[j];
  return sum;
}
MD_HD double normalize(State &a,int n) {
  double biggest=0.;
  for(int j=0;j<n;++j) biggest=fmax(biggest,fabs(a.x[j]));
  if(!(biggest>0.)||!isfinite(biggest)) return NAN;
  for(int j=0;j<n;++j) a.x[j]/=biggest;
  const double norm=MD_SQRT(dot(a,a,n));
  for(int j=0;j<n;++j) a.x[j]/=norm;
  return biggest*norm;
}

// Scaled cosine, sin(q h)/q, and its vertical derivative for a layer.
// expm1 retains the continuous limit on the evanescent side of q=0.
MD_HD void vertical(double k,double kb,double h,double &co,double &s,double &z) {
  const double q2=(k+kb)*(k-kb),q=MD_SQRT(fabs(q2)),arg=q*h;
  if(q2<0.) {
    double sn; MD_SINCOS(arg,&sn,&co); s=sn/q; z=-sn*q;
  } else if(q2>0.) {
    const double sn=arg<16.?-.5*MD_EXPM1(-2.*arg):.5;
    co=1.-sn; s=sn/q; z=sn*q;
  } else {co=1.; s=h; z=0.;}
}
MD_HD State halfspace(const Layer &l,double omega,double k,int wave) {
  const double rho=l.p[3],vs=l.p[2],kb=omega/vs;
  const double rb=MD_SQRT((k+kb)*(k-kb));
  State out;
  if(wave) {out.x[0]=rho*rb;out.x[1]=1./(vs*vs);}
  else {
    const double ka=omega/l.p[1],ra=MD_SQRT((k+ka)*(k-ka));
    const double b=vs/omega,gk=2.*b*b,g=gk*k*k;
    out.x[0]=rho*rho*((g-1.)*(g-1.)-g*gk*ra*rb);
    out.x[1]=-rho*ra; out.x[2]=rho*(g-1.-gk*ra*rb);
    out.x[3]=rho*rb; out.x[4]=k*k-ra*rb;
  }
  return out;
}
MD_HD State boundary(const Layer &l,double omega,double k,bool water) {
  State b; b.x[0]=1.;
  if(water) {
    double co,s,z; vertical(k,omega/l.p[1],l.p[0],co,s,z);
    b.x[0]=co; b.x[1]=-l.p[3]*s;
    normalize(b,2);
  }
  return b;
}
// Matrix follows the production row-vector convention, x_next = x A.
MD_HD void matrix(const Layer &l,double omega,double k,int wave,double a[5][5]) {
  const double h=l.p[0],vs=l.p[2],rho=l.p[3],kb=omega/vs;
  if(wave) {
    double co,s,z; vertical(k,kb,h,co,s,z);
    const double mu=rho*vs*vs;
    a[0][0]=co; a[0][1]=s/mu; a[1][0]=mu*z; a[1][1]=co;
  } else {
    const double ka=omega/l.p[1];
    const double ra=MD_SQRT((k+ka)*fabs(k-ka)),rb=MD_SQRT((k+kb)*fabs(k-kb));
    const auto vars=dunkin_var(ra*h,rb*h,ra,rb,k,ka,kb,h);
    const double b=vs/omega,gk=2.*b*b;
    dunkin_dnka(k*k,gk*k*k,gk,rho,vars,a);
  }
}
MD_HD State propagate(const double a[5][5],const State &in,int n) {
  State out;
  for(int j=0;j<n;++j)
    for(int i=0;i<n;++i) out.x[j]+=in.x[i]*a[i][j];
  return out;
}
MD_HD double residual(const Inputs &m,double omega,double c,State *history=nullptr,double *norms=nullptr) {
  const int n=m.wave?2:5,top=m.vs[0]==0.?1:0,last=m.layers-1;
  const double k=omega/c;
  State x=halfspace(m.layer(last),omega,k,m.wave);
  if(!isfinite(normalize(x,n))) return NAN;
  if(history) history[last]=x;
  for(int j=last-1;j>=top;--j) {
    double a[5][5]; matrix(m.layer(j),omega,k,m.wave,a);
    x=propagate(a,x,n);
    const double norm=normalize(x,n);
    if(!isfinite(norm)) return NAN;
    if(history) history[j]=x;
    if(norms) norms[j]=norm;
  }
  const auto b=boundary(m.layer(0),omega,k,!m.wave&&top);
  return dot(b,x,n);
}

MD_HD double polish(const Inputs &m,double w,double c,double low,double high) {
  const double limit=fmin(.001*c,.9*fmin(c-low,high-c));
  double span=fmin(limit,2e-7*c);
  for(int i=0;i<15&&span>0.;++i) {
    double lo=c-span,hi=c+span;
    double fl=residual(m,w,lo),fh=residual(m,w,hi);
    if(!isfinite(fl)||!isfinite(fh)) return NAN;
    if(fl==0.) return lo;
    if(fh==0.) return hi;
    if((fl<0.)!=(fh<0.)) {
      // Strictly local, safeguarded root refinement. Bisection also works
      // near very steep roots and does not depend on the search precision.
      for(int q=0;q<56;++q) {
        double mid=lo+.5*(hi-lo),fm=residual(m,w,mid);
        if(!isfinite(fm)) return NAN;
        if(fm==0. || hi-lo<16.*DBL_EPSILON*c) return mid;
        if((fm<0.)==(fl<0.)) lo=mid; else hi=mid;
      }
      return lo+.5*(hi-lo);
    }
    if(span>=limit) break;
    span=fmin(limit,span*2.);
  }
  return NAN;
}

MD_HD double c_derivative(const Inputs &m,double w,double c,double h) {
  // Use absolute dc here so the public outputs are dc/dp in model units.
  double previous=NAN;
  for(int i=0;i<10&&h>64.*DBL_EPSILON*c;++i,h*=.5) {
    const double plus=residual(m,w,c+h),minus=residual(m,w,c-h);
    const double slope=(plus-minus)/(2.*h);
    if(isfinite(previous)&&isfinite(slope)) {
      const double rich=(4.*slope-previous)/3.;
      const double err=fabs(rich-slope)+16.*DBL_EPSILON*(fabs(plus)+fabs(minus))/h;
      if(fabs(rich)>1e3*err && fabs(rich)>DBL_MIN) return rich;
    }
    previous=slope;
  }
  return NAN;
}

enum class Part { solid, half, water };
MD_HD State layer_response(Part part,const Layer &l,double w,double k,int wave,
                           const State &input,int n) {
  if(part==Part::water) return boundary(l,w,k,true);
  State q;
  if(part==Part::half) q=halfspace(l,w,k,wave);
  else {double a[5][5];matrix(l,w,k,wave,a);q=propagate(a,input,n);}
  if(!isfinite(normalize(q,n))) q.x[0]=NAN;
  return q;
}
// Differentiate the local normalized state, projecting component differences
// before division so small sensitivities survive near-orthogonal adjoints.
MD_HD double layer_derivative(Part part,const Layer &l,int param,double w,double k,int wave,
                             const State &input,const State &adj,int n,double dc,double c) {
  double scale=l.p[param];
  if(!(scale>0.)) scale=c/w; // characteristic length for a zero-thickness layer
  double step=1e-4*scale;
  if(part==Part::half&&param==2) step=fmin(step,.2*(l.p[2]-c));
  const bool right=(param==0&&l.p[0]==0.);
  State base;
  if(right) base=layer_response(part,l,w,k,wave,input,n);
  double previous=NAN;
  for(int it=0;it<9&&step>32.*DBL_EPSILON*scale;++it,step*=.5) {
    Layer plus=l,minus=l;plus.p[param]+=step;
    if(right) minus.p[param]+=2.*step; else minus.p[param]-=step;
    const auto u=layer_response(part,plus,w,k,wave,input,n);
    const auto v=layer_response(part,minus,w,k,wave,input,n);
    State delta;
    for(int j=0;j<n;++j) delta.x[j]=right?4.*(u.x[j]-base.x[j])-(v.x[j]-base.x[j])
                                           :u.x[j]-v.x[j];
    const double slope=-dot(delta,adj,n)/(2.*step*dc);
    if(isfinite(previous)&&isfinite(slope)) {
      const double rich=(4.*slope-previous)/3.;
      if(fabs(rich-slope)<=2e-5*(1e-3*c/scale+fabs(rich))) return rich;
    }
    previous=slope;
  }
  return NAN;
}

MD_HD void fill(double *values,uint8_t *flags,int count,uint8_t flag) {
  for(int j=0;j<count;++j){values[j]=NAN;flags[j]=flag;}
}

MD_HD void compute(const Inputs &m,double period,double root,double prev,double next,
                   double low,double high,double close_rtol,const int *params,int count,
                   State *history,double *norms,double *out,uint8_t *flags) {
  const int L=m.layers,n=m.wave?2:5,top=m.vs[0]==0.?1:0;
  uint8_t error=0;
  if(!isfinite(root)||root<=0.) error=missing_root;
  else if((isfinite(prev)&&root-prev<=close_rtol*root) ||
          (isfinite(next)&&next-root<=close_rtol*next)) error=close_root;
  high=fmin(high,m.vs[L-1]);
  if(isfinite(prev)) low=fmax(low,.5*(prev+root));
  if(isfinite(next)) high=fmin(high,.5*(next+root));
  if(!error && !(root>low&&root<high)) error=polish_failed;
  const double omega=two_pi<double>()/period;
  const double c=error?NAN:polish(m,omega,root,low,high);
  if(!error&&!isfinite(c)) error=polish_failed;
  // Detect a nearby mode just above the last returned slot, where a caller
  // requesting K modes may have truncated the neighbor used for isolation.
  if(!error&&!isfinite(next)) {
    const double limit=fmin(high,c/(1.-fmin(close_rtol,.5)));
    double last=0.;
    for(int i=0;i<=12;++i) {
      const double frac=i==0?1e-5:static_cast<double>(i)/12.;
      const double x=c+(limit-c)*frac;
      if(!(x>c+32.*DBL_EPSILON*c&&x<high)) continue;
      const double sample=residual(m,omega,x);
      if(isfinite(sample)&&last!=0.&&((last<0.)!=(sample<0.)||sample==0.)) {error=close_root;break;}
      last=sample;
    }
  }
  const double dc=error?NAN:c_derivative(m,omega,c,fmin(1e-4*c,.2*fmin(c-low,high-c)));
  if(!error&&!isfinite(dc)) error=ill_conditioned;
  if(!error) {
    const double f=residual(m,omega,c,history,norms);
    if(!isfinite(f)) error=nonfinite;
    else if(fabs(f/dc)>1e-10*c) error=ill_conditioned;
  }
  if(error){fill(out,flags,count*L,error);return;}

  // This structural zero is meaningful only after all root checks passed.
  if(m.wave && count==1 && params[0]==1) {
    for(int j=0;j<L;++j) {out[j]=0.; flags[j]=0;}
    return;
  }

  const double k=omega/c;
  State adj=boundary(m.layer(0),omega,k,!m.wave&&top);
  for(int layer=0;layer<L;++layer) {
    const Layer l=m.layer(layer);
    const Part part=layer<top?Part::water:(layer==L-1?Part::half:Part::solid);
    const State input=part==Part::solid?history[layer+1]:State{};
    const State direction=part==Part::water?history[top]:adj;
    for(int j=0;j<count;++j) {
      int p=params[j],offset=j*L+layer;
      uint8_t flag=0; double value=0.;
      if(part==Part::water&&p==2) {value=NAN;flag=fixed_parameter;}
      else if((part==Part::half&&p==0)||(m.wave&&(p==1||part==Part::water))||
              (part!=Part::half&&l.p[0]==0.&&p!=0)) value=0.;
      else {
        value=layer_derivative(part,l,p,omega,k,m.wave,input,direction,n,dc,c);
        if(!isfinite(value)) flag=unstable;
      }
      out[offset]=value; flags[offset]=flag;
    }
    if(part!=Part::solid) continue;
    double a[5][5]; matrix(l,omega,k,m.wave,a);
    State q;
    double norm;
    if(norms) {q=history[layer]; norm=norms[layer];}
    else {q=propagate(a,input,n); norm=normalize(q,n);}
    const double along=dot(q,adj,n);
    State next_adj;
    for(int i=0;i<n;++i)
      for(int j=0;j<n;++j) next_adj.x[i]+=a[i][j]*((adj.x[j]-along*q.x[j])/norm);
    adj=next_adj;
  }
}
} // namespace sensitivity
} // namespace md
