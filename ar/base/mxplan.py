"""Conditional Ar benchmark. I, primary elevation H, mean auxiliary offset D, row splitting S, angle phi."""
from harmonics import m,loss,polar,spec,B,GAIN,d,raw,batch
import response as rs
import numpy as np,pandas as pd
from itertools import product
import sys,time
from dataclasses import replace
from pathlib import Path
from scipy.stats import qmc
from functools import lru_cache
from numpy.polynomial.chebyshev import chebvander
G='M';e=.08;alpha=-2.849517335526828;media=m.media[17][:2]
models=Path('../models')
# Fixed primary study. 8 unseen (height,offset) pairs and 4 two-row cases with matching single-row controls.
geos=[(24.5,42.,0),(25.5,49.5,0),(28,44.5,0),(29.5,47.5,0),(32.5,44.5,0),(34,47.5,0),(36.5,42.5,0),(37.5,50.,0)]
geos+=[(h,q,3.)for h,q,s in geos[2:6]]
curr=np.arange(8.3,14,.8)
tests=np.array([(i,*g,p) for g,i,p in product(geos,curr,[0.,90.])])
# 8 corners, 6 face centers, 14 fixed space-filling inputs.
q0=np.array(list(product((-1,1),repeat=3)))
q1=np.vstack([q0,np.eye(3),-np.eye(3),2*qmc.LatinHypercube(3,seed=771).random(14)-1])
train=np.array([(11+3*x,31+8*y,46+5*z,0.,p) for (x,y,z),p in product(q1,[0.,90.])])
def coil(h):return replace(B,zc=float(h)*.001)
def perm(em,V):return V.reshape(em.mesh.nz,em.nh,-1).transpose(1,0,2).astype(complex).copy()
@lru_cache(None)
def ext(g,h,q,s,p):
    em=m.getop(g);b=coil(h)
    v=perm(em,sum(em.loop(a,0.,b.zc,0.)for a in b.radii))
    f=perm(em,sum(.5*em.loop(.07,float(t)*.001,.020,0.) for t in [q-s,q+s]))
    r=np.exp(1j*np.deg2rad(p))
    for k,c in [(1,alpha*e*e*r),(2,e),(3,e*r)]:
        v[2*k-1]+=c.real*GAIN[k-1]*f[2*k-1]
        v[2*k]+=c.imag*GAIN[k-1]*f[2*k-1]
    w=v.ravel()
    return (0.,0.,np.zeros_like(w),w)
def obs(n,pts):
    y=polar(n);v=spec(y)/y.mean(-1)
    return np.real(v*np.exp(-1j*np.deg2rad(pts[:,4]))),y.mean(-1)
def chk():
    print(len(train),len(tests),curr)
    for k in (1,2):assert set(train[:,k]).isdisjoint(set(tests[:,k]))
    assert set(train[:,0]).isdisjoint(set(tests[:,0]))
    assert not np.any(train[:,3])
if __name__=='__main__':
    chk()
    for name,pts in [('train',train),('tests',tests)]:pd.DataFrame(pts,columns='I H D S phi'.split()).to_csv(d/(name+'.csv'),index=False)
