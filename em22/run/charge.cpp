#include <complex>
#include <vector>
using Z=std::complex<double>;
// PEC wall potential zero. Node coordinate relaxation for min ||E + grad(phi)||_S.
extern "C" void conserve(int n, Z *field, const double *p, const double *s, int steps, double relax){
    const int N=n*n*n, x=n*n,y=n;
    std::vector<Z> f(N),u(N);
    std::vector<double> inv(N);
    auto ex=field,ey=ex+N,ez=ey+N;auto a=p,b=a+N;
    for(int i=1;i<n;i++)for(int j=1;j<n;j++)for(int k=1;k<n;k++){
        int t=x*i+y*j+k;
        inv[t]=relax/(a[t]+a[t-x]+b[t]+b[t-y]+s[t]+s[t-1]);
        f[t]=a[t]*ex[t]-a[t-x]*ex[t-x]+b[t]*ey[t]-b[t-y]*ey[t-y]+s[t]*ez[t]-s[t-1]*ez[t-1];
    }
    for(int l=0;l<steps;l++)for(int parity=0;parity<2;parity++)
    for(int i=1;i<n;i++)for(int j=1;j<n;j++)for(int k=1+((parity+i+j)&1);k<n;k+=2){
        int t=x*i+y*j+k;
        Z xp=i+1==n?Z(0):u[t+x],yp=j+1==n?Z(0):u[t+y],zp=k+1==n?Z(0):u[t+1];
        Z r=f[t]+a[t]*xp+a[t-x]*u[t-x]+b[t]*yp+b[t-y]*u[t-y]+s[t]*zp+s[t-1]*u[t-1];
        u[t]=(1-relax)*u[t]+inv[t]*r;
    }
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)for(int k=0;k<n;k++){
        int t=x*i+y*j+k;
        ex[t]+=(i+1==n?Z(0):u[t+x])-u[t];
        ey[t]+=(j+1==n?Z(0):u[t+y])-u[t];
        ez[t]+=(k+1==n?Z(0):u[t+1])-u[t];
    }
}
