#include <vector>
#include <cmath>
#include <complex>
using Z=std::complex<double>;
// Eliminate along z for each transverse wavenumber. Interior unknowns 1..n-1.
extern "C" void tridiag(int n,int b,double om,const double *k2,const double *p,Z *out) {
    double h=n*n;
    std::vector<Z> fac(n);
    for(int j=0;j<n*n;j++){
        Z* y=out+j*n;
        y[0]=fac[0]=0.;
        for(int z=1;z<n;z++){
            Z d=Z(2.+k2[j]/h,om*p[z]/h)-fac[z-1];
            fac[z]=conj(d)/norm(d);
            y[z]=(y[z-1]+(z==b?Z(0.,-om/n):Z(0.)))*fac[z];
        }
        for(int z=n-2;z>=1;z--)y[z]+=fac[z]*y[z+1];
    }
}
