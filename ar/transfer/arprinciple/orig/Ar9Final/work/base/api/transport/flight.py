"""Isotropic direct-flight kernel, zero exterior source, enlarged-domain approximation.
All dimensions and units are inherited from transport44.
"""
from functools import lru_cache
from types import FunctionType
from time import process_time
import numpy as np
from scipy.fft import rfft,irfft
from scipy.sparse.linalg import LinearOperator,cg
import physics as p
import transport44 as rt

def box(m,w):
    # Same cell size and axis, aligned extension to radius w*R and height w*H.
    assert w>=1 and w%2==1
    z0=(w-1)*m.nz//2
    nz,nr=w*m.nz,w*m.nr
    r=m.dr*(np.arange(nr)+.5)
    h=rt.wall_D/p.bvel
    Z=np.diff(np.eye(nz),axis=0)/m.dz;Z=Z.T@Z
    Z[0,0]+=1/(m.dz*(h+.5*m.dz));Z[-1,-1]+=1/(m.dz*(h+.5*m.dz))
    F=np.diff(np.eye(nr),axis=0)/m.dr
    L=(F.T@np.diag(.5*(r[1:]+r[:-1]))@F)/np.sqrt(r[None,:]*r[:,None])
    L[-1,-1]+=nr*m.dr/r[-1]/(m.dr*(h+.5*m.dr))
    mm=2*np.sin(np.arange(m.nt//2+1)*p.pi/m.nt)/(2*p.pi/m.nt)
    lr,V=np.linalg.eigh(L+np.array([np.diag((a/r)**2) for a in mm]))
    lz,U=np.linalg.eigh(Z)
    return lr[:,None,:]+lz[None,:,None],V[:,:m.nr,:],U[z0:z0+m.nz,:]

class Flight:
    action=rt.Radiation.action
    net=rt.Radiation.net
    def __init__(self,m,i,w):
        self.m=m
        self.s=m.sv
        self.lam,self.V,self.U=box(m,w)
        self.a=rt.symbol(self.lam,i)
        self.base=rt.operator(m,i)
        self.dw=self.base.dw
    def solve(self,C,src,prev,tol):
        m=self.m
        den=self.base.neutral+C.mean()
        diag=C+self.dw
        N=m.v.size
        def act(y):
            rad=self.action(y,self.a)
            diff=self.base.action(y,rt.t[3]*self.base.lam)
            return (diff+rad+diag*y.reshape(m.shape)).ravel()
        def prec(y):
            return self.base.action(y,1./den).ravel()
        def op(fn):return LinearOperator((N,N),matvec=fn,dtype=float)
        yy,info=cg(op(act),(self.s*src).ravel(),x0=(self.s*prev).ravel(),M=op(prec),rtol=tol*.25,atol=0,maxiter=120)
        if info:raise ArithmeticError(('flight CG',info))
        return yy.reshape(m.shape)/self.s

@lru_cache(16)
def operator(m,i,w=3):return Flight(m,i,w)

@lru_cache(4)
def engine(w):
    def ref(m,i):return operator(m,i,w)
    local=dict(vars(rt),operator=ref)
    funcs={f.__name__:FunctionType(f.__code__,local,f.__name__,f.__defaults__) for f in (rt.groups,rt.check)}
    return FunctionType(p.compute.__code__,dict(vars(p),**funcs),'run',p.compute.__defaults__)

def solve(i,d,I,g='ax',*,beta=None,tol=None,relax=.79,w=3):
    B=rt.t[0] if beta is None else float(beta)
    if not 0<B<1:raise ValueError(B)
    return engine(w)((i,B),d,I,g,tol=tol,relax=relax)

if __name__=='__main__':
    for i in (0,1):
        X=[];D=[];cpu=[]
        for I in [7.5,13.]:
            tic=process_time()
            x,b=solve(i,p.base,I)
            cpu.append(process_time()-tic);X.append(x);D.append(b)
            print(i,I,cpu[-1],b,flush=True)
        np.savez('transport/flight_ax%d.npz'%i,X=X,diag=D,cpu=cpu)
