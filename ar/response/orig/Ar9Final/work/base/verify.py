"""Independent current-control and plasma-absorbed-power-control Ar checks. No surrogate called."""
from refs import source,m,clock
import numpy as np
from layouts import cases,mirrors,tilts,fresh,fresh_end
from thermal import loss
from public import sectors
from pathlib import Path
import sys,multiprocessing as mp,os
from itertools import product
import traceback
dest=Path('../raw');dest.mkdir(exist_ok=True)
def power(d,Q,grid,tol=8e-9):
    m.setup(17)
    em=m.getop(grid)
    m.model49.emop=lambda g:em
    m.physics.fac52=lambda n:1.-loss(n,.45)
    exec(m.patched52(m.chk),m.physics.__dict__)
    fn=m.exact(17,'53',True)
    run=fn.__closure__[list(fn.__code__.co_freevars).index('fn')].cell_contents
    ns=dict(run.__globals__);exec(m.patched52(m.branch.src),ns)
    for relax in [.79,.50,.32]:
        try:
            x,z=ns['compute'](m.media[17][:2],d,6.,'53',target=Q,tol=tol,relax=relax)
            assert max(z[1:6])<1e-6
            return x,z
        except Exception as e:err=repr(e)
    raise RuntimeError((Q,err))
def pair(g,I,grid='H',target=False):
    em=m.getop(grid);fail=em.failures;rec=[]
    for p,d in enumerate(m.make(*cases[g])):
        original=em._circuit
        ext=source(em,g,d)
        em._circuit=lambda _:ext
        em.last=None
        try:
            if target:
                targetI=I if np.ndim(I)==0 else I[p]
                x,z=power(d,targetI,grid)
                assert abs(z[6]/targetI-1)<1.e-8
            else:
                x,z=m.forward(17,lambda n:loss(n,.45),d,I,grid)
                z=np.r_[z,I]
        finally:em._circuit=original;em.last=None
        assert max(z[1:6])<1.e-6 and z[7]<1e-7 and np.isfinite(x).all() and fail==em.failures
        rec.append((sectors(x[2]),z))
    return [np.array(v)for v in zip(*rec)]
def work(job):
    grid,g,I,both=job
    file=dest/f'{grid}_{g}_{I:.7f}.npz'
    if file.exists():return 'skip'
    t=clock()
    try:
        s,z=pair(g,I,grid)
        data=dict(s=s,z=z,I=I,g=g,grid=grid,cpuI=clock()-t)
        if both:
            q=np.sqrt(np.prod(z[:,6]));t1=clock()
            r,c=pair(g,q,grid,True)
            data.update(y=r,w=c,Q=q,cpuQ=clock()-t1)
        np.savez(file,**data)
        return f'{grid} {g} {I} ok {clock()-t:.2f}'
    except Exception:
        return 'ERROR '+str(job)+' '+traceback.format_exc()
def batch(jobs,n):
    with mp.get_context('fork').Pool(n) as pool:
        for i,res in enumerate(pool.imap_unordered(work,jobs,chunksize=1)):print(i+1,'of',len(jobs),res,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='primary':
        jobs=[('H',g,I,False)for I in [7,17,11]for g in mirrors+list(tilts)]
        jobs+=[('H',g,I,True)for I in [7,17,11]for g in range(fresh,fresh_end)]
        batch(jobs,6)
    else:
        print(work(('H',97,7.,True)))
