"""Ar stationary bulk. Real spatial Fourier coefficients, same RF phase. No passive ring in this test."""
from verify import m,loss
import numpy as np,pandas as pd
from pathlib import Path
import time,sys,multiprocessing as mp
from functools import lru_cache
from math import gcd
from dataclasses import replace
d=Path('../data');raw=Path('../raw')
current=11.
Z=.020
GAIN=[5.174563247281087,17.13786825605082,57.388401819279444]
B=m.physics.Loops((.031,.048,.065,.082),0,.031,0,0)
def polar(P):
    nz,nr,nt=P.shape[-3:]
    w=np.clip(nz/3-np.arange(nz),0,1)/(nz/3)
    u=np.diff(np.minimum(1,2*np.linspace(0,1,nr+1))**2)
    return np.einsum('...ijk,i,j->...k',P,w,u)
def spec(a,k=1):
    t=(np.arange(a.shape[-1])+.5)*2*np.pi/a.shape[-1]
    return (a*np.exp(1j*k*t)).mean(axis=-1)
@lru_cache(None)
def pattern(grid,k):
    em=m.getop(grid)
    def perm(v):
        return v.reshape(em.mesh.nz,em.nh,-1).transpose(1,0,2).astype(complex).ravel()
    h=perm(sum(em.loop(r,0.,B.zc,0.)for r in B.radii))
    if k==0:return h
    f=perm(em.loop(.07,.046,Z,0.))
    z=f.reshape(em.nh,-1).copy()
    z[np.arange(em.nh)!=2*k-1]=0
    return z.ravel()*GAIN[k-1]
def spatial(grid,coeff):
    em=m.getop(grid);h=pattern(grid,0).copy()
    for k,a in coeff.items():
        f=pattern(grid,k).reshape(em.nh,-1)
        z=h.reshape(em.nh,-1)
        z[2*k-1]+=a.real*f[2*k-1];z[2*k]+=a.imag*f[2*k-1]
    return 0.,0.,np.zeros_like(h),h
def coeffs(test,e,phi=None):
    a,b=map(int,test[:2])
    phase=np.pi*gcd(a,b)/a if phi is None else phi
    w=.4 if test.endswith('amp') else 1
    return [{a:e,b:e},{a:e,b:w*e*np.exp(1j*phase)}]
def run(grid,coef,beta,I=current,target=None,tol=1.e-10):
    em=m.getop(grid)
    ext=spatial(grid,coef);em.last=None;orig=em._circuit
    em._circuit=lambda _:ext
    try:
        if target is None:x,z=m.forward(17,lambda n:loss(n,beta),B,I,grid,tol)
        else:
            m.setup(17);m.model49.emop=lambda g:em
            m.physics.fac52=lambda n:1.-loss(n,beta)
            exec(m.patched52(m.chk),m.physics.__dict__)
            fn=m.exact(17,'53',True)
            fun=fn.__closure__[list(fn.__code__.co_freevars).index('fn')].cell_contents
            ns=dict(fun.__globals__);exec(m.patched52(m.branch.src),ns)
            x,z=ns['compute'](m.media[17][:2],B,6.,'53',target=target,tol=tol,relax=.79)
        assert z[7]<2e-8 and max(z[1:6])<2.e-7
        if em.failures:raise RuntimeError('EM failed')
        return np.stack([polar(X) for X in x]),z,x
    finally:em._circuit=orig;em.last=None
def filename(grid,test,eps,beta):return raw/f'{grid}_{test}_{eps:.7f}_{beta:.2f}.npz'
def job(args):
    grid,test,eps,beta=args;file=filename(*args)
    if file.exists():return 'skip'
    t=time.process_time();n0=[];v=[];w=[];start=coeffs(test,eps)
    for c in start:
        u,z,x=run(grid,c,beta);n0.append(x[0]);v.append(u);w.append(z)
    q=np.log(w[1][6]/w[0][6]);y=np.array(v)[:,2];a=spec(np.log(y[1]/y[0]));yy=y[1]-y[0]
    h=spec(yy)/y.mean()
    np.savez_compressed(file,s=v,z=w,eps=eps,grid=grid,test=test,beta=beta,n=n0,cpu=time.process_time()-t)
    return f'{args} dq={q:.8g} log1={abs(a):.7g} pow1={abs(h):.7g} cpu={time.process_time()-t:.2f}'
def batch(f,jobs,workers=6):
    with mp.get_context('fork').Pool(workers)as pool:
        for i,r in enumerate(pool.imap_unordered(f,jobs)):print(i+1,'/',len(jobs),r,flush=True)
if __name__=='__main__':
    es=[.16,.12,.08,.06,.04,.03,.02]
    if sys.argv[1]=='quick':print(job(('H','23',.08,0.)))
    if sys.argv[1]=='series':
        specs=[('H',t,0.)for t in ('12','23','23amp','24')]+[('H','23',.45),('V','23',0.),('V','23',.45)]
        batch(job,[(g,t,e,b) for g,t,b in specs for e in es])
