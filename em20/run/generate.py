"""Only this module and scoring modules access true material tables."""
from observation import *
def truth(c):
    v=np.random.default_rng(7511+c).random(6)
    return np.array([1.12,6,5,1.,1.,1.])+v*np.array([1.16,4.,5.,3.,3.,3.])
def simulate(c,k,n=96,theta=None):
    K,f,t=cal(n,k)
    tags=layers(t,k)
    if k==3:tags[n-1:]+=3
    E=np.linalg.solve(np.diag((truth(c) if theta is None else theta)[tags])-1j*K,f)
    # complex 64 stored on N=24. Vertical edge center halfway between two fine samples.
    r=n//N
    h=E[r-1:n-1:r]
    if k!=3:return h
    v=E[n-1:]
    return np.r_[h,.5*(v[r//2-1::r]+v[r//2::r])]
if __name__=='__main__':
    np.savez('observations.npz',**{name:np.array([simulate(c,k) for c in range(12)],dtype='c8') for k,name in enumerate(('host','ta','tb','tm'))})
from itertools import product
corners=list(product((1.,4.),repeat=3))
def endpoint(c,j):
    return np.r_[truth(c)[:3],corners[j]]
if __name__=='__main__':
    np.savez('extra.npz',tm=np.array([[simulate(c,3,theta=endpoint(c,j)) for c in range(12)] for j in range(8)],dtype='c8'))
