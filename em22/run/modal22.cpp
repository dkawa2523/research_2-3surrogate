// Shared 2- or 3-channel layered resolvent. Orthogonal transforms in NumPy.
// Unknown order h-tangent at z=1..d, z-normal at 0..d-1. Factors T,L within each k.
#include <complex>
#include <cmath>
using Z=std::complex<double>;
constexpr int d=8,n=24,N=n*n,M=d*N;
const double omega=4*std::acos(-1.)*std::acos(-1.);
const Z c(0,-n*n/omega);
extern "C" void factors(const double *r,const double *skin,const double *p,const double *s,Z *plan){
 for(int i=0;i<N;i++){
  Z *P=plan+i*6*d,*T=P,*L=P+2*d,*q=L+2*d,*m=q+d;
  double k=r[i];Z h(0,-k*k/omega);
  for(int j=0;j<d;j++){q[j]=1./(s[j]+h); m[j]=Z(0,k*n/omega)*q[j];}
  for(int b=0;b<2;b++){
   Z *A=b?L:T;
   for(int j=0;j<d;j++){
    Z a=b?c*s[j]*q[j]:c;
    Z v=p[j]+a+(b?0.:h);
    if(j<d-1)v+=b?c*s[j+1]*q[j+1]:c;
    else if(!b)v+=Z(0,-skin[i]/omega);
    A[j+d]=j>0?a*A[j-1]:0.;
    A[j]=1./(v-a*A[j+d]);
   }
  }
 }
}
inline void solve(Z *v,const Z *A){
 for(int j=1;j<d;j++)v[j]+=A[j+d]*v[j-1];
 v[d-1]*=A[d-1];
 for(int j=d-2;j>=0;j--)v[j]=A[j]*v[j]+A[j+1+d]*v[j+1];
}
template<bool full>
void apply(const double *x,const double *y,const Z *plan,Z *z){
 for(int i=0;i<N;i++){
  Z a[d],b[d];const Z *t=plan+i*6*d,*l=t+2*d,*q=l+2*d,*m=q+d;
  for(int j=0;j<d;j++){
    int k=i+j*N;
    a[j]=-y[i]*z[k]+x[i]*z[k+M]; b[j]=x[i]*z[k]+y[i]*z[k+M];
    if(full)b[j]-=m[j]*z[k+2*M]-(j==d-1?Z(0):m[j+1]*z[k+2*M+N]);
  }
  solve(a,t);solve(b,l);
  for(int j=0;j<d;j++){
    int k=i+j*N;
    z[k]=x[i]*b[j]-y[i]*a[j];z[k+M]=y[i]*b[j]+x[i]*a[j];
    if(full)z[k+2*M]=q[j]*z[k+2*M]-m[j]*(b[j]-(j?b[j-1]:Z(0)));
  }
 }
}
extern "C" void inverse(int h,const double *x,const double *y,const Z *plan,Z *z){
 if(h==2)apply<false>(x,y,plan,z);else apply<true>(x,y,plan,z);
}
// C = -(Dz^T)^-1 Dh^T, upper normal current zero. Output = C x.
extern "C" void lift(const Z *x,Z *z){
 for(int j=d-1;j>=0;j--){
  for(int ix=1;ix<n;ix++)for(int iy=1;iy<n;iy++){
   int k=j*N+ix*n+iy;
   z[k]=(j==d-1?Z(0):z[k+N])+x[k]-x[k-n]+x[k+M]-x[k+M-1];
  }
 }
}
// Add C^T z to h.
extern "C" void fold(const Z *z,Z *h){
 Z v[N]={};
 for(int j=0;j<d;j++){
  for(int t=0;t<N;t++)v[t]+=z[j*N+t];
  for(int ix=0;ix<n;ix++)for(int iy=0;iy<n;iy++){
   int t=ix*n+iy,k=j*N+t;
   h[k]+=v[t]-(ix<n-1?v[t+n]:Z(0));h[k+M]+=v[t]-(iy<n-1?v[t+1]:Z(0));
  }
 }
}
