"""Coordinates, geometry and physical operator. No import of validation data."""
from base import *
import itertools as it
from types import SimpleNamespace
from multiprocessing import get_context
from functools import lru_cache
def grid(nr=18,nz=12,nt=32):
    return SimpleNamespace(t=(np.arange(nt)+.5)*2*np.pi/nt,z=(np.arange(nz)+.5)*.1/nz,nr=nr,nz=nz,nt=nt)
def current(z):return 11.5*np.exp(.36*np.asarray(z)[...,0])
def nodes():
    P=bank()['P'];return np.c_[np.log(P[:,0]/11.5)/.36,P[:,3:6],np.zeros((9,4))]
@lru_cache(None)
def modes_wall(nz,nr):
    return np.stack([wall0(j,nz,nr)-.32 for j in (3,5,7)])
# Control coordinates q,b,d,s,v. b controls top/bottom/side, s/v are independent wall variations.
def native(a):
    q,b,d,s,v=np.atleast_2d(a).T
    return np.column_stack([.82*q,.86*b,.20*b,-.20*b,5*d,2.39*s,2.39*v,np.zeros_like(q)])
def wall_at(a,m):
    z=native(a)[0]
    b=.32+np.einsum('k,kij->ij',z[1:4],modes_wall(m.nz,m.nr))
    return W2(b,m,z[5:])
def setup():
    l=engine()
    em,f=l.rs.setup('M',0.,False);m=em.mesh
    def F(X,z,tol=2.e-10):
        w=wall_at(z,m)
        l.update(3.,w,f)
        assert np.array_equal(l.ph.gas.wallmul(m),w)
        em.last=None
        y,_=f(l.media,replace(l.coil(31.),dx=.015*z[2]),float(current(native(z)[0])),'53',tol=tol,state=X)
        assert not em.failures and np.isfinite(y).all()
        return y
    return F,m
def terms(d,p):
    return list(it.combinations_with_replacement(range(d),p))
def poly(a,inds):
    x=np.atleast_2d(a)
    return np.column_stack([np.prod(x[:,i],axis=1) if i else np.ones(len(x)) for i in inds])
def periodic(m):
    return np.cos(np.arange(4)[:,None]*m.t)
def decomp(x,Y):
    return (x.reshape(-1,32)@Y.T*np.array([1.,2,2,2])/32).T.reshape(4,4,12,18)
def expand(z,Y):
    return (z.reshape(4,-1).T@Y).reshape(4,12,18,32)
def bweights(a):
    return poly(a,[()]+[(i,) for i in range(4)]+[(i,i) for i in range(4)])
def interpol(a):
    return bweights(a)@np.linalg.inv(bweights(nodes()))
def predict_taylor(C,a,start=0,order=3):
    y=C[0].copy()
    for p in range(1,order+1):
        y+=np.tensordot(poly(a[start:],terms(8-start,p))[0],C[p],axes=1)
    return expand(y,periodic(grid()))
