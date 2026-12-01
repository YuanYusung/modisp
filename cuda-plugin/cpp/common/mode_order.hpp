// Count P-SV eigenfrequencies below omega at fixed horizontal wavenumber.
// Each short solid segment contributes its exact dynamic stiffness. Block LDL
// elimination accumulates its negative inertia (Wittrick-Williams count).
#pragma once
#include "common/physics.hpp"

namespace md {
namespace spectrum {
struct Sym2 { double a,b,d; };

MD_HD int negatives(Sym2 s, double &det) {
  const double scale=fmax(fabs(s.a),fmax(fabs(s.b),fabs(s.d)));
  if(!(scale>0.)||!isfinite(scale))return -1;
  det=s.a*s.d-s.b*s.b;
  if(!isfinite(det)||fabs(det)<128.*DBL_EPSILON*scale*scale)return -1;
  return det<0.?1:(s.a+s.d<0.?2:0);
}

// State is (Ur, Uz, Tr/(mu*k), Tz/(mu*k)); ux=i*Ur, sigma_xz=i*Tr.
MD_HD bool segment(double step,double vp,double vs,double c,double mu,
                   Sym2 &top,double cross[4],Sym2 &bottom) {
  const double ratio=(vs/vp)*(vs/vp),lambda=1.-2.*ratio,w=(c/vs)*(c/vs);
  const double a[4][4]={{0.,-1.,1.,0.},{lambda,0.,0.,ratio},
                        {4.*(1.-ratio)-w,0.,0.,-lambda},{0.,-w,1.,0.}};
  double e[4][4]={},term[4][4]={};
  for(int j=0;j<4;++j)e[j][j]=term[j][j]=1.;
  // step is limited by both vertical and horizontal wavenumbers.
  for(int n=1;n<=24;++n) {
    double size=0.;
    for(int i=0;i<4;++i){
      double row[4]={};
      for(int j=0;j<4;++j)for(int l=0;l<4;++l)row[j]+=term[i][l]*a[l][j];
      for(int j=0;j<4;++j){term[i][j]=row[j]*(step/n);e[i][j]+=term[i][j];size=fmax(size,fabs(term[i][j]));}
    }
    if(n>=6&&size<2e-17)break;
  }
  const double det=e[0][2]*e[1][3]-e[0][3]*e[1][2];
  if(!(det>0.)||!isfinite(det))return false;
  double b[2][2]={{mu*e[1][3]/det,-mu*e[0][3]/det},
                  {-mu*e[1][2]/det,mu*e[0][2]/det}};
  top={b[0][0]*e[0][0]+b[0][1]*e[1][0],b[0][0]*e[0][1]+b[0][1]*e[1][1],
       b[1][0]*e[0][1]+b[1][1]*e[1][1]};
  bottom={e[2][2]*b[0][0]+e[2][3]*b[1][0],e[2][2]*b[0][1]+e[2][3]*b[1][1],
          e[3][2]*b[0][1]+e[3][3]*b[1][1]};
  for(int i=0;i<2;++i)for(int j=0;j<2;++j)cross[2*i+j]=-b[i][j];
  return true;
}

MD_HD int count(const double *h,const double *vp,const double *vs,const double *rho,
                int layers,double k,double c,double step_limit) {
  constexpr double pi=3.14159265358979323846;
  if(!(k>0.&&c>0.&&c<vs[layers-1]))return -1;
  Sym2 surface{0.,0.,0.};
  int n=0,first=0;
  if(vs[0]==0.) {
    first=1;
    const double q2=(c/vp[0])*(c/vp[0])-1.,kh=k*h[0],q=sqrt(fabs(q2)),x=q*kh;
    double compliance=kh;
    if(x>1e-8) {
      if(q2>0.) {
        if(x>1e6||fabs(cos(x))<1e-10)return -1;
        n=static_cast<int>(floor(x/pi+.5)); // pressure-free, rigid-base acoustic poles
        compliance=tan(x)/q;
      } else compliance=tanh(x)/q;
    }
    surface.d=-rho[0]*c*c*compliance;
  }
  for(int l=first;l<layers-1;++l) {
    if(h[l]==0.)continue;
    const double kh=k*h[l],length=kh*fmax(1.,c/vs[l]);
    if(!(length<32768.*step_limit))return -1;
    const int pieces=1+static_cast<int>(length/step_limit);
    Sym2 top,bottom;
    double b[4];
    if(!segment(kh/pieces,vp[l],vs[l],c,rho[l]*vs[l]*vs[l],top,b,bottom))return -1;
    for(int s=0;s<pieces;++s) {
      const Sym2 pivot={surface.a+top.a,surface.b+top.b,surface.d+top.d};
      double det;
      const int negative=negatives(pivot,det);
      if(negative<0)return -1;
      n+=negative;
      const double x=(pivot.d*b[0]-pivot.b*b[2])/det,
                   y=(pivot.a*b[2]-pivot.b*b[0])/det,
                   u=(pivot.d*b[1]-pivot.b*b[3])/det,
                   v=(pivot.a*b[3]-pivot.b*b[1])/det;
      surface={bottom.a-b[0]*x-b[2]*y,bottom.b-b[0]*u-b[2]*v,
               bottom.d-b[1]*u-b[3]*v};
    }
  }
  const int l=layers-1;
  const double b2=(c/vs[l])*(c/vs[l]),a2=(c/vp[l])*(c/vp[l]);
  const double p=sqrt(1.-a2),s=sqrt(1.-b2),mu=rho[l]*vs[l]*vs[l];
  // Rationalized 1-p*s remains significant even in the static limit.
  const double one=(a2+b2-a2*b2)/(1.+p*s),factor=mu*b2/one;
  surface.a+=factor*p; surface.b+=mu*(b2/one-2.); surface.d+=factor*s;
  double det;
  const int last=negatives(surface,det);
  return last<0?-1:n+last;
}
} // namespace spectrum

MD_HD int rayleigh_mode_order(const double *h,const double *vp,const double *vs,
                              const double *rho,int L,double omega,double root) {
  if(!isfinite(root)||!(root>0.&&omega>0.))return -1;
  const double k=omega/root;
  // Require exactly one spectral crossing on both nested intervals, using
  // different element partitions to expose ill-conditioned eliminations.
  int previous=-1;
  for(int pass=0;pass<6;++pass){
    const double radii[]={5e-5,1e-5,3e-6,1e-6,3e-7,1e-7};
    const double delta=radii[pass],step=pass%2 ? .58 : .83;
    const int lo=spectrum::count(h,vp,vs,rho,L,k,root*(1.-delta),step);
    const int hi=spectrum::count(h,vp,vs,rho,L,k,root*(1.+delta),step);
    if(lo>=0 && hi==lo+1) {
      if(previous==lo)return lo;
      previous=lo;
    } else previous=-1;
  }
  return -1;
}
} // namespace md
