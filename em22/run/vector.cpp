#include <algorithm>
#include <complex>
#include <vector>
#include <cstdlib>
#include <cmath>
using Z=std::complex<double>;
using V=std::vector<Z>;
template<int n> static inline void xform(const double* __restrict m,int stride,const double* __restrict fr,double* __restrict to){
 for(int i=0;i<n;i++) {
    double v[2*n]={};
    for(int j=0;j<n;j++){
       double c=m[i*n+j]; const double* w=fr+j*stride;
       for(int l=0;l<2*n;l++)v[l]+=c*w[l];
    }
    std::copy_n(v,2*n,to+i*stride);
 }
}
template<int n> void pass(Z *u, Z *tmp, const double *X,const double *Y,const double *Ztr){
 double *a=(double*)u,*b=(double*)tmp;
 for(int i=0;i<n;i++) xform<n>(X,2*n*n,a+i*2*n,b+i*2*n);
 for(int i=0;i<n;i++) xform<n>(Y,2*n,b+i*2*n*n,a+i*2*n*n);
 for(int i=0;i<n*n;i++) {
    double v[2*n]={};
    for(int j=0;j<n;j++){
       double x=a[2*i*n+2*j],y=a[2*i*n+2*j+1];const double* w=Ztr+j*n;
       for(int l=0;l<n;l++){v[2*l]+=x*w[l];v[2*l+1]+=y*w[l];}
    }
    std::copy_n(v,2*n,a+2*i*n);
 }
}
struct Basis{
 int n,N;
 std::vector<double> mat[3],tr[3];
 Basis(int n):n(n),N(n*n*n){
  for(int i=0;i<3;i++){
    mat[i].resize(n*n);tr[i].resize(n*n);
    for(int u=0;u<n;u++)for(int v=0;v<n;v++){
      double val=(i==0 ? 2*sin(M_PI*u*v/n): i==1 ? 2*cos(M_PI*u*(v+.5)/n) : (v==0 ? 1.0 : 2*cos(M_PI*v*(u+.5)/n)));
      mat[i][u*n+v]=tr[i][v*n+u]=val;
    }
  }
 }
 void transform(Z *q,int i,int inv,Z *tmp){
    int c=1+inv;
    auto X=mat[i==0?c:0].data(),Y=mat[i==1?c:0].data(),Zt=tr[i==2?c:0].data();
    switch(n){
#define GRID(a) case a:pass<a>(q,tmp,X,Y,Zt);break;
      GRID(6) GRID(8) GRID(10) GRID(12) GRID(14) GRID(16) GRID(18) GRID(20) GRID(24)
      default:{
        const double *axes[]={X,Y,mat[i==2?c:0].data()};
        for(int a=0;a<3;a++){
            int stride=a==0?n*n:a==1?n:1;
            for(int b=0;b<N;b++){
                const double *row=axes[a]+(b/stride%n)*n;
                int offset=b-b/stride%n*stride;
                Z val=0;
                for(int t=0;t<n;t++)val+=row[t]*q[offset+t*stride];
                tmp[b]=val;
            }
            std::copy_n(tmp,N,q);
        }
      }
    }
 }
};
extern "C" Basis* make(int n){return new Basis(n);}
extern "C" void release(Basis *b){delete b;}
extern "C" void transform(Basis *b,Z *x,int comp,int inv){V tmp(b->N);b->transform(x,comp,inv,tmp.data());}
extern "C" int run(Basis *b,const Z* J,const double *m,const Z* G,double tol,int steps,Z* E) {
  int N=b->N,M=3*N;
  V f(M),r(M),v(M),x(M),work(3*N),tmp(N);
  auto green=[&](const Z* q, Z* out){
    std::copy(q,q+M,out);
    for(int i=0;i<3;i++)b->transform(out+i*N,i,0,tmp.data());
    for(int j=0;j<N;j++){
      Z a=out[j],c=out[j+N],d=out[j+2*N];
      out[j]=G[j]*a+G[j+N]*c+G[j+3*N]*d;
      out[j+N]=G[j+N]*a+G[j+2*N]*c+G[j+4*N]*d;
      out[j+2*N]=G[j+3*N]*a+G[j+4*N]*c+G[j+5*N]*d;
    }
    for(int i=0;i<3;i++)b->transform(out+i*N,i,1,tmp.data());
  };
  green(J,E);
  Z rho=0;double scale=0,err=0;
  std::vector<double> root(M);
  for(int j=0;j<M;j++){
    root[j]=std::sqrt(m[j]);
    E[j]=-E[j];
    v[j]=r[j]=root[j]*E[j];
    rho+=r[j]*r[j];
    scale+=std::norm(J[j]);err+=m[j]*std::norm(r[j]);
  }
  int k=0;
  while(err>tol*tol*scale && k<steps) {
    k++;
    for(int j=0;j<M;j++)f[j]=root[j]*v[j];
    green(f.data(),work.data());
    Z den=0;
    for(int j=0;j<M;j++){
      work[j]=v[j]+root[j]*work[j];den+=v[j]*work[j];
    }
    if(std::abs(den)<1.e-290 || std::abs(rho)<1.e-290)return -1;
    Z alpha=rho/den,nrho=0;err=0;
    for(int j=0;j<M;j++){
      x[j]+=alpha*v[j];r[j]-=alpha*work[j];
      nrho+=r[j]*r[j];err+=m[j]*std::norm(r[j]);
    }
    Z beta=nrho/rho;rho=nrho;
    for(int j=0;j<M;j++)v[j]=r[j]+beta*v[j];
  }
  if(k){
    for(int j=0;j<M;j++)f[j]=root[j]*x[j];
    green(f.data(),work.data());
    for(int j=0;j<3*N;j++)E[j]-=work[j];
  }
  return (err<=tol*tol*scale)? k:-1;
}
