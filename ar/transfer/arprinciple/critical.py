"""Predict the scalar measurement at which the local fixed-point iteration has eigenvalue +1."""
from common import *
import pandas as pd
def crossing(i,A,G,linearized,w,v,J):
    # G = dn/du, Z = [I I]. E = d(h',r')/dn at fixed old h,r.
    n=len(w)
    E=(linearized(np.eye(n))-linearized(np.zeros_like(G)))[:,:n]
    p=np.stack([w,v],axis=1)
    Ap=np.linalg.solve(A,p)
    R=np.linalg.solve(np.eye(2*n)-J,E@Ap)
    B=p.T@Ap+(p.T@G)@(R[:n]+R[n:])
    roots=np.roots([B[0,0],B[0,1]+B[1,0],B[1,1]])
    assert np.isreal(roots).all() and np.min(roots)<0<np.max(roots)
    assert np.linalg.slogdet(np.eye(2*n)-J)[0]<0
    a=np.max(roots)
    vals=[]
    for f in [.8,1.,1.2]:
        vec=np.array([a*f,1.])
        q=p@vec
        Aq=Ap@vec
        # Compare determinant-based prediction with the full constrained spectrum.
        L=linearized(G-np.outer(Aq,q@G)/(q@Aq))
        ev=np.linalg.eigvals(L)
        root=ev[np.argmin(abs(ev-1))]
        ratio=(vec@B@vec)/(q@Aq)
        vals.append(dict(case=i,negative_root=np.min(roots),critical=a,factor=f,alpha=f*a,ratio=ratio,rho=np.max(abs(ev)),near_real=root.real,near_imag=root.imag,n_out=np.sum(abs(ev)>1.+1e-9)))
    return vals
