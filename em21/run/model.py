"""PEC box. Padded edge components: sine axes exclude boundaries, cosine axes are centered."""
import os
for s in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[s]='1'
import numpy as np
from scipy.fft import dst,dct,idct
from scipy.linalg import eigh_tridiagonal
from scipy.special import j0,j1,jn_zeros,roots_legendre
from numpy.linalg import norm
from functools import lru_cache
from pathlib import Path
import pandas as pd
import hashlib
from time import perf_counter_ns
from multiprocessing import Pool
om=4*np.pi**2
def freeze(file,names):
    Path(file).write_text(''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+' '+f+'\n' for f in names))
def check(file):
    for line in Path(file).read_text().splitlines():
        v,k=line.split()
        assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==v,k
def trig(X,i,inv=False):
    # axial coordinate left in physical space for horizontal transforms
    u=X
    for j in range(2):
        if j==i: u=(idct if inv else dct)(u,type=2,axis=j,norm='ortho')
        else:
            idx=(slice(None),)*j+(slice(1,None),)
            y=np.zeros_like(u)
            y[idx]=dst(u[idx],type=1,axis=j,norm='ortho')
            u=y
    return u
def ht(X,inv=False):
    return np.stack([trig(x,i,inv) for i,x in enumerate(X)])
def zt(X,inv=False):
    A=np.zeros_like(X)
    A[:2,:,:,1:]=dst(X[:2,:,:,1:],type=1,axis=-1,norm='ortho')
    A[2]=(idct if inv else dct)(X[2],type=2,axis=-1,norm='ortho')
    return A
def zcurl(A,k):
    return ksq(k)*A-k*np.einsum('i...,i...->...',k,A)
def ksq(k):return (k*k).sum(axis=0)
@lru_cache(None)
def geom(n):
    z=np.arange(n)/n
    t=2*n*np.sin(.5*np.pi*z)
    k=np.array(np.meshgrid(t,t,t,indexing='ij'))
    r=np.hypot(t[:,None],t[None,:])
    # x,y frequencies, longitudinal vectors span sin-sin scalar gradients
    a=1+.75*np.exp(-((z-.63)/.195)**2)
    D=n*np.diff(np.pad(np.eye(n-1),((1,1),(0,0))),axis=0)
    l,Q=eigh_tridiagonal(2*n*n/a[1:],-n*n/np.sqrt(a[1:-1]*a[2:]))
    V=Q/np.sqrt(a[1:,None])
    return t,k,r,a,l,V,D
def cfg(n,coil,height,body,alpha,shift=None,zc=None):
    t,k,r,a,_,_,_=geom(n)
    u=np.arange(n)/n;x,y=np.meshgrid(u+.5/n,u+.5/n,indexing='ij')
    cx,cy,rx,ry={'round':(.5,.5,.355,.355),'offset':(.68,.40,.29,.29),'oval':(.51,.57,.425,.215),'tilt':(.42,.5,.29,.24)}[coil]
    if shift is not None:cx,cy=shift
    def psi(cx,cy,rx,ry):return np.maximum(1-((x-cx)/rx)**2-((y-cy)/ry)**2,0.)**4
    p=psi(cx,cy,rx,ry)
    if coil=='tilt':p=p+1j*.77*psi(.66,.54,.21,.29)
    F=dct(dct(p,axis=0,norm='ortho'),axis=1,norm='ortho')
    F/=norm(r*F)
    drive=np.stack([t[None,:]*F,-t[:,None]*F])
    b=round(n*height)
    assert 0<b<n
    m=np.zeros((2,n,n,n))
    for i in range(2):
        x=(u+(i==0)*.5/n)[:,None,None];y=(u+(i==1)*.5/n)[None,:,None];z=u[None,None,:]
        xc,yc=(.5,.5) if body=='center' else (.665,.57)
        if zc is None:zz=.58
        else:zz=zc
        shape=np.exp(-((x-xc)/.175)**2-((y-yc)/.15)**2)
        vertical=np.exp(-((z-zz)/.145)**2)
        if body=='flat':shape=1.
        if body=='column':vertical=1.
        if body=='lobe':
            shape=shape+.74*np.exp(-((x-.33)/.145)**2-((y-.38)/.158)**2)
        m[i]=alpha*shape*vertical
    return drive,b,m
def main_cases(n):
    for coil in ['round','offset','oval']:
        for height in [1/6,1/3,1/2,2/3]:
            for body in ['center','column','side']:
                for d in [.1,.5,2.,9.]:yield (n,coil,height,body,d)
    for coil in ['round','offset','oval']:
        for body,d in [('flat',9.),('side',0.)]:yield (n,coil,.5,body,d)
def edgenorm(A):return norm(A.ravel())
def power(X,S):
    n=X.shape[1]
    p=np.zeros((n,n,n))
    for i in range(len(X)):
        v=.5*abs(X[i])**2*S[i]
        for j in range(3):
            if j!=i:
                # both wall values zero
                v=(v+np.roll(v,-1,axis=j))*.5
        p+=v
    return p
