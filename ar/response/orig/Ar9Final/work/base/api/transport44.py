"""NL44 reference medium with explicit nonlocal resonance radiation.
i=0 Doppler, i=1 Voigt with natural linewidth. See transport/README.md.
The common RF and electron solver is imported unchanged from NL43.
"""
from functools import lru_cache
from types import FunctionType
import numpy as np
from scipy.fft import rfft, irfft
from scipy.special import wofz
from scipy.sparse.linalg import LinearOperator,cg,spsolve
from numpy.polynomial.legendre import leggauss
import physics as p

A = 1.19e8                       # spontaneous emission frequency (s^-1)
wav = 106.666e-9                 # effective 4s resonance wavelength (m)
width = np.sqrt(2*p.C.k*p.Tg/p.M)/wav
alpha0 = p.gas.Ng*wav**2*A*3./(8*np.pi**1.5*width)
wall_D = 1.e-12                  # use Mesh.diag's Dirichlet limit
t = (.50,1.90,None,.245,.81)     # beta, transfer k, unused, neutral D and gamma

def symbol(lam,i,order=80):
    """Frequency-averaged net radiative decay on eigenvalues of -Delta."""
    if i not in (0,1):
        raise IndexError(i)
    a=i*A/(4*np.pi*width)
    q,w=leggauss(order)
    u=(1+q)/2
    # Gaussian and Lorentz wings. Include the Jacobian and both sides of the line.
    x=np.r_[5*u,5/u]
    w=np.r_[5*w,5*w/(u*u)]
    profile=wofz(x+1j*a).real
    mass=profile*w/np.sqrt(np.pi)
    mass/=mass.sum()
    result=np.zeros_like(lam,dtype=float)
    k=np.sqrt(lam)
    for weight,phi in zip(mass,profile):
        if weight<1e-24:continue
        y=k/(alpha0*phi)
        result+=weight*(1.-np.arctan(y)/np.where(y>0,y,1.))
    return np.where(k>0,A*result,0.)

class Radiation:
    def __init__(self,m,i,order):
        self.m=m
        self.lam,self.V,self.U=m.diag(wall_D)
        self.a=symbol(self.lam,i,order)
        self.s=m.sv
        self.neutral=t[3]*self.lam+self.a
        # Difference between the physical neutral wall law and photon loss.
        wall_ext=wall_D/p.bvel
        self.dw=(p.surface(m,t)-t[3]*(m.wallr/(.5*m.dr+wall_ext)+m.wallz/(.5*m.dz+wall_ext)))/m.v
    def action(self,x,f):
        """x = sqrt(volume) times scalar field; symmetric spectral operator."""
        m,V,U=self.m,self.V,self.U
        z=x.reshape(m.shape)
        y=(rfft(z,axis=2) if m.nt>1 else z).transpose(2,0,1)
        out=(U@((U.T@y@V)*f)@V.transpose(0,2,1)).transpose(1,2,0)
        return irfft(out,n=m.nt,axis=2) if m.nt>1 else out
    def net(self,r):
        return self.action(self.s*r,self.a)/self.s
    def solve(self,C,src,prev,tol):
        diag=C+self.dw
        shift=C.mean()
        den=self.neutral+shift
        inv=1/den
        v=diag-shift
        N=v.size
        # Use symmetric positive-definite split to keep CG valid.
        root=np.sqrt(inv)
        B=lambda z:self.action(z,root)
        def apply(z):
            return z+B(v*B(z)).ravel()
        rhs=B(self.s*src).ravel()
        y0=self.action(self.s*prev,1./root).ravel()
        z,info=cg(LinearOperator((N,N),matvec=apply,dtype=float),rhs,x0=y0,rtol=tol*.25,atol=0,maxiter=90)
        if info:raise ArithmeticError(('radiation CG',info))
        return B(z)/self.s

@lru_cache(18)
def operator(m,i,order=80):
    return Radiation(m,i,order)

def groups(m,spec,n,T,h,r,tol):
    i,B=spec
    D=t[3]
    S,a,b,l=p.factors(n,T,h+r,t)
    v=m.v
    W=p.surface(m,t)
    rhs=v*((1-B)*S+b*r)
    L=p.graph(m,D*m.g,W+v*(l+a))
    if m.nt==1:h1=spsolve(L,rhs.ravel()).reshape(m.shape)
    else:h1=p.lin(m,L,rhs,D,(W.sum()/m.vol+(l+a).mean())/D,h,tol)
    r1=operator(m,i).solve(l+b,B*S+a*h1,r,tol)
    return h1,r1

def check(m,spec,n,T,P,h,r):
    i,B=spec
    q=operator(m,i).net(r)
    # The equilibrium equations need the product of population and net loss only.
    diag=p.check(m,(B,t[1],q/(1000*r),*t[3:]),n,T,P,h,r)
    assert min(h.min(),r.min(),T.min(),n.min())>0
    assert (m.v*q).sum()>0
    return diag

# Keep the NL43 iteration/acceleration/stopping rules without mutating physics.
compute=FunctionType(p.compute.__code__,dict(vars(p),groups=groups,check=check),'compute',p.compute.__defaults__)
def solve(i,d,I,g='ax',*,beta=None,tol=None,relax=.79):
    B=t[0] if beta is None else float(beta)
    if not 0 < B < 1: raise ValueError(B)
    return compute((i,B),d,I,g,tol=tol,relax=relax)
