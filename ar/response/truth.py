"""Fresh high-accuracy verification solves after freezing. No initial guess from surrogate."""
from plans import *
import subprocess
lab=None
def jobs():
    for g in ['M','V']:
        for j,a in enumerate(A0()):yield g,j,a
def one(job):
    global lab
    if lab is None:lab=engine()
    g,j,a=job;tic=time.process_time()
    em=lab.m.getop(g);em.last=None;m=em.mesh
    w=wall_at(a,m);lab.update(3.,w)
    d=replace(lab.coil(31.),dx=.015*a[2])
    x,y=lab.m.forward(17,lambda n:lab.loss(n,0.),d,float(current(native(a)[0])),g,2e-11)
    assert np.isfinite(x).all() and x[:3].min()>0 and max(abs(y[1:6]))<2e-7 and abs(y[7])<2e-8 and not em.failures
    np.testing.assert_allclose(lab.ph.gas.wallmul(m),w)
    sec=time.process_time()-tic
    np.savez_compressed(ROOT/f'ref/{g}{j}.npz',x=x,y=y,cpu=sec,a=a,w=w)
    return g,j,round(sec,3),float(max(abs(y[1:6])))
if __name__=='__main__':
    subprocess.run(['sha256sum','--quiet','-c','prior.sha256'],check=True)
    (ROOT/'ref').mkdir()
    with get_context('fork').Pool(5,maxtasksperchild=5) as p:
        for j,x in enumerate(p.imap_unordered(one,list(jobs())),1):print(j,*x,flush=True)
