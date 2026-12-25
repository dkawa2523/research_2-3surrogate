"""Exploration only. Compare circumferentially balanced 8-sector contrasts at centered drive."""
import os, sys, csv
from pathlib import Path
from multiprocessing import get_context
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'arprinciple'
sys.path.insert(0,str(BASE))
from angular import engine, shapes, coil, gamma
A=np.array([1.,1.,-1.,1.,1.,-1.,-1.,-1.])
assert not any(np.all(np.roll(t,i)==-A) for t in (A,A[::-1]) for i in range(8))
def make(s,z,m,turn=0):
    assert m.nt%8==0
    pat=np.repeat(np.roll(A,turn),m.nt//8)
    assert pat.mean()==0
    assert np.allclose(np.sort(pat),np.sort(-pat))
    assert np.allclose(abs(np.fft.rfft(pat)),abs(np.fft.rfft(-pat)))
    w=.32+.215*z*s*shapes(m.nr,m.nz)[1][1,...,None]*pat
    return w
lab=None
def calculate(job):
    global lab
    g,s,t,k=job
    if lab is None:lab=engine()
    em=lab.m.getop(g);em.last=None;m=em.mesh
    w=make(s,t,m,k)
    lab.update(3.,w)
    y,d=lab.m.forward(17,lambda n:lab.loss(n,0.),coil(lab,np.zeros(9)),11.5,g,2.e-11)
    assert np.isfinite(y).all() and y[:3].min()>0 and max(abs(d[1:6]))<2e-7 and abs(d[7])<2e-8 and not em.failures
    np.testing.assert_allclose(lab.ph.gas.wallmul(m),w)
    n,te,p,u=y
    j=gamma(n,te,w)[-1]
    a=m.area
    area=a.sum()
    volume=m.v.sum()
    return dict(grid=g,t=t,sign=s,shift=k,flux=1e17*(a*j).sum(),nbar=1.e17*(n*m.v).sum()/volume,watts=d[6],Jrms=np.sqrt((a*(j-j.mean(axis=-1,keepdims=True))**2).sum()/area)/((a*j).sum()/area),balance=max(abs(d[1:6])),rf=abs(d[7]))
def main():
    jobs=[(g,s,t,0) for g,ts in [('M',[1.,.5,.25,.125]),('V',[1.,.5,.25])] for t in ts for s in (1,-1)]
    jobs.extend([('M',1,1.,1),('V',1,1.,1)])
    with get_context("fork").Pool(int(sys.argv[1])) as pool:
        tab=list(pool.imap_unordered(calculate,jobs))
    tab=sorted(tab,key=lambda r:(r['grid'],r['t'],r['shift'],-r['sign']))
    with open(HERE/'sector.csv','w') as a:
        f=csv.DictWriter(a,fieldnames=list(tab[0]));f.writeheader();f.writerows(tab)
    summarize(tab)
def summarize(tab):
    for g in ('M','V'):
        def vals(f,t,s,k):
            return next(float(r[f]) for r in tab if r['grid']==g and int(r['sign'])==s and int(r['shift'])==k and float(r['t'])==t)
        for f in ['flux','nbar','watts','Jrms']:
            rot=abs(vals(f,1.,1,1)/vals(f,1.,1,0)-1)
            ts=sorted({float(r['t']) for r in tab if r['grid']==g},reverse=True)
            v=[200*(vals(f,t,1,0)-vals(f,t,-1,0))/(vals(f,t,1,0)+vals(f,t,-1,0)) for t in ts]
            print(g,f,'A-B relative %',v,'lower two slope',np.log2(abs(v[-2]/v[-1])),'rotation diff frac',rot)
if __name__=='__main__':
    if sys.argv[1]=='read':
        with open(HERE/'sector.csv') as fp:summarize(list(csv.DictReader(fp)))
    else:main()
