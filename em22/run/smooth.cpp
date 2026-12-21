#include <complex>
#include <memory>
using Z = std::complex<double>;
// Precompute curl(W) at faces (units of h curl). Transverse edge values on
// far walls are zero. The near walls are stored as padded zeros.
template<int d>
static inline void faces(int n, const Z* W, Z* __restrict out){
    int a=n*n,b=n,m=a*n;
    auto v=W+((d+1)%3)*m, w=W+((d+2)%3)*m;
    for(int i=d==0;i<n;i++) for(int j=d==1;j<n;j++){
        int t=i*a+j*b;
        const Z* wp=d==0?(j+1<n?w+t+b:nullptr):d==1?w+t+1:(i+1<n?w+t+a:nullptr);
        const Z* vp=d==0?v+t+1:d==1?(i+1<n?v+t+a:nullptr):(j+1<n?v+t+b:nullptr);
        for(int k=d==2;k<n;k++){
            Z u = (d==1?k+1<n:wp!=nullptr) ? wp[k]:Z(0);
            Z z = (d==0?k+1<n:vp!=nullptr) ? vp[k]:Z(0);
            out[t+k]=(u-w[t+k])-(z-v[t+k]);
        }
    }
}
// Jacobi diagonal D = S - i*4*n*n/omega. E <- E - tau * inv(D) * (A E + J).
template<int d>
static inline void update(int n,Z* __restrict E, const double* __restrict S, const Z* __restrict J,
                          const Z* __restrict curl, double tau,double h){
    int a=n*n,b=n,m=a*n,q=d==0?b:d==1?1:a,r=d==0?1:d==1?a:b;
    auto v=curl+((d+1)%3)*m,w=curl+((d+2)%3)*m;
    for(int i=d!=0;i<n;i++)for(int j=d!=1;j<n;j++){
        int u=i*a+j*b;
        for(int k=d!=2;k<n;k++){
            int t=u+k,l=t+d*m;
            Z c=(w[t]-w[t-q])-(v[t]-v[t-r]);
            double p=S[l],f=tau/(p*p+16*h*h);
            double x=E[l].real(),y=E[l].imag();
            double rx=J[l].real()+x*p+h*c.imag(), ry=J[l].imag()+y*p-h*c.real();
            E[l]=Z(x-f*(p*rx-4*h*ry),y-f*(p*ry+4*h*rx));
        }
    }
}
extern "C" void jacobi(int n,Z* E,const double* S,const Z* J,int steps,double tau,double omega,Z* C){
    int m=n*n*n;
    double h=n*n/omega;
    for(int l=0;l<steps;l++){
        faces<0>(n,E,C);faces<1>(n,E,C+m);faces<2>(n,E,C+2*m);
        update<0>(n,E,S,J,C,tau,h);update<1>(n,E,S,J,C,tau,h);update<2>(n,E,S,J,C,tau,h);
    }
}
