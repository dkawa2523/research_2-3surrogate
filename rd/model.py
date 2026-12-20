"""One real radial loading, all 96 cell averages. No 3-D geometries used here."""
import os
for s in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[s]='1'
import numpy as np
from scipy.linalg import eigh_tridiagonal
from functools import lru_cache
from numpy.linalg import norm
from pathlib import Path
import pandas as pd
from multiprocessing import Pool
import hashlib
n=32; nr=96
def radial():
    r=(np.arange(nr)+.5)/nr
    j=np.arange(1,nr)
    eig,V=eigh_tridiagonal(nr*(np.r_[j,0]+np.r_[0,j])/r, -nr*j/np.sqrt(r[1:]*r[:-1]))
    eig[0]=0.
    s=np.sqrt(2*r/nr)
    return eig,V,s,((.05+(r>.65))*s)@V
L,V,s,q=radial()
mu=L[1]
def props(seed,d,N=n):
    # Dimensionless height is 1. d is nominal height divided by diffusion length.
    gen=np.random.default_rng(seed+37625)
    z=(np.arange(N)+.5)/N
    def curve(z):
        if seed%2==0:
            return np.exp(gen.uniform(-.5,.5,6)[np.minimum((6*z).astype(int),5)])
        return np.exp(.28*np.sin(2*np.pi*z+gen.uniform(0,6.28))+.22*np.cos(4*np.pi*z+gen.uniform(0,6.28)))
    return N*curve((np.arange(N-1)+1)/N),d*d*curve(z)/N,curve(z)/N
def solve(mat,l=L,b=0):
    c,k,a=mat
    z=(k+np.r_[0.,c]+np.r_[c,0.])[:,None]+a[:,None]*l
    f=np.zeros_like(z);f[b]=1.
    for i in range(1,len(z)):
        x=c[i-1]/z[i-1]
        z[i]-=c[i-1]*x
        if i>b:f[i]+=f[i-1]*x
    f[-1]/=z[-1]
    for i in range(len(z)-2,-1,-1):
        f[i]=(f[i]+c[i]*f[i+1])/z[i]
    return f
def field(u):
    return (u*q)@V.T/s
def fullgap(u,v):return norm((u-v)*q)/norm(u*q)
def column(c,u,b):
    # exact from one measured response column, no extra solve
    j=np.minimum(np.arange(len(u)),b)
    return u*u[b]*(1/u[0]+np.r_[0.,np.cumsum(1./(c*u[:-1]*u[1:]))])[j]
def contrast(C,E):return norm(C-E)/(norm(C)+norm(E))
def make_pair(mat,i,p,u=None):
    if u is None:u=solve(mat)
    c,k,a=[x.copy() for x in mat]
    z=c[i]*(1-u[i+1,:2]/u[i,:2])
    c[i:]*=1-p;k[i+1:]*=1-p;a[i+1:]*=1-p
    k[i]+=p*z[0];a[i]+=p*(z[1]-z[0])/mu
    return c,k,a
def sensitivities(mat,u):
    # For each cut, the scaled lower half adds a one-port shunt above.
    # The diagonal of the full inverse is obtained by the chain identity.
    c,k,a=mat
    z=c[:,None]*(1-u[1:]/u[:-1])
    gap=z[:,0,None]+(z[:,1]-z[:,0])[:,None]*L/mu-z
    gap[:,:2]=0.
    Gii=np.empty_like(u);Gii[0]=u[0]
    for i in range(1,len(u)):
        r=u[i]/u[i-1]
        Gii[i]=Gii[i-1]*r*r+r/c[i-1]
    # normalized sensitivity vectors ||G[:,i]|| per wavelength
    colnorm=np.empty_like(z)
    for i in range(len(c)):
        v=np.vstack([Gii[:i]*u[i]/u[:i],u[i:]*Gii[i]/u[i]])
        colnorm[i]=norm(v,axis=0)
    rel=gap*colnorm*u[:-1]*q/norm(u*q)
    den=gap*Gii[:-1]
    assert den.min()>-1e-10
    return z,rel,den
def candidates(mat,eps,frac=.30):
    c,k,a=mat;u=solve(mat)
    z,A,B=sensitivities(mat,u)
    bound=frac*np.minimum.reduce([np.ones(len(c)),k[:-1]/z[:,0],a[:-1]*mu/(z[:,1]-z[:,0])])
    hi=bound.copy();lo=hi*0
    if eps is None:return hi
    for _ in range(42):
        p=(hi+lo)*.5
        y=norm(A*p[:,None]/(1+B*p[:,None]),axis=1)
        ok=y<=eps*.9999
        lo[ok]=p[ok];hi[~ok]=p[~ok]
    return lo
def choose(mat,u,p,b):
    c=mat[0];g=column(c,u[:,0],b)
    edge=1/(c*u[:-1,0]*u[1:,0])
    path=np.r_[0.,np.cumsum(edge)]
    diff=np.maximum(path[np.minimum(b,np.arange(len(u)))][None,:]-path[:-1,None],0)
    d=diff*(p/(1-p))[:,None]*(u[:,0]*u[b,0])[None,:]
    vals=norm(d,axis=1)/(norm(g)+norm(g[None,:]+d,axis=1))
    ix=int(vals.argmax())
    return ix,p[ix],vals[ix]
