"""Known apparatus and joint test design. No evaluation data or learned coefficients."""
from common import ROOT,bank,engine,replace
import numpy as np
from itertools import combinations_with_replacement as comb
from scipy.stats import qmc
from functools import lru_cache
from scipy.constants import k,e,u
from types import SimpleNamespace
def grid(nr=18,nz=12,nt=32):
    return SimpleNamespace(t=(np.arange(nt)+.5)*2*np.pi/nt,z=(np.arange(nz)+.5)*.1/nz,nr=nr,nz=nz,nt=nt)

# Inputs and geometry are public for all arms.
def coords():
    return np.c_[np.r_[np.log(np.array([7.5,11.5,15.5])/11.5)/.4,np.zeros(6)],
                 np.r_[np.zeros((3,3)),np.repeat(np.eye(3),2,axis=0)*np.tile([1,-1],3)[:,None]],np.zeros((9,3))]
def amp(x):return 11.5*np.exp(.4*x[...,0])
def bins(nold,nnew,p):
    v=np.linspace(0,1,nold+1)**p;w=np.linspace(0,1,nnew+1)**p
    return np.maximum(0,np.minimum(w[1:,None],v[None,1:])-np.maximum(w[:-1,None],v[None,:-1]))/np.diff(w)[:,None]
@lru_cache(None)
def shapes(nr,nz):
    a=np.load(ROOT/'geometry.npz')['basis']
    B=np.zeros((3,nz,nr))
    B[:2,[0],:]=a[:2,[0],:]@bins(18,nr,2).T
    B[1,-1,:]=bins(18,nr,2)@a[1,-1,:]
    B[2,:,-1]=bins(12,nz,1)@a[2,:,-1]
    D=np.zeros((2,nz,nr))
    s=np.clip(((np.arange(nz)+.5)/nz-.09)/.82,0,1)
    r=np.clip((np.arange(nr)+.5)/nr*18/17,0,1)
    D[0,:,-1]=np.sin(np.pi*s)**2
    D[1,-1]=np.sin(np.pi*r)
    return B,D
def wall(x,m):
    B,D=shapes(m.nr,m.nz)
    x0=.32+np.einsum('i,ijk->jk',x[1:4],B)
    x1=.145*np.einsum('i,ijk->jk',x[5:],D)
    w=x0[...,None]+x1[...,None]*np.cos(m.t)
    assert w.min()>.04 and w.max()<.62,(x,w.min(),w.max())
    return w
def coil(lab,x):return replace(lab.coil(31.),dx=.013*x[4])
def gamma(n,T,w):
    D=1.6e-4*2.687e25*k*330/3*(T+k*330/e)
    return n/(1/(w*np.sqrt(e*T/(39.948*u)))+.05/n.shape[-3]/D)
def design(seed):
    # Orthogonalize input columns by QR downstream. Only inspect geometric conditioning here.
    q=-np.cos(np.pi*qmc.LatinHypercube(7,seed=seed).random(56))
    return q*np.array([.81,.75,.75,.75,1,1,1])+np.array([-.09,0,0,0,0,0,0])
def held():
    r=np.random.default_rng(642311)
    vals=[]
    # 12 new current and wall profiles; reverse the bottom variation alone in each pair.
    for i in range(12):
        q=r.uniform(-.90,.72)
        b=r.uniform(.24,.74,3)*r.choice([-1,1],3)
        x=r.uniform(.38,.99,3)
        x[1]*=(-1)**i
        for sign in [1,-1]:
            vals.append(np.r_[q,b,x[:2],sign*x[2]])
    return np.asarray(vals)
if __name__=='__main__':
    with bank() as z:
        np.savez('geometry.npz',basis=z['basis'])
        np.testing.assert_allclose(amp(coords()),z['P'][:,0])
        for x,y in zip(coords(),z['walls']):np.testing.assert_allclose(wall(x,grid())[...,0],y)
    A=held()
    np.savetxt('held.csv',A,delimiter=',',fmt='%.17g')
    for m in [grid(),grid(26,18,48)]:
        w=np.stack([wall(a,m) for a in A])
        print(w.shape,w.min(),w.max(),amp(A).min(),amp(A).max())
