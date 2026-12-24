"""NL53 synthetic Ar challenge. k is known, the scalar thermal law is hidden."""
from isocore52 import *
from setup50 import variant
import sys
from itertools import product
assert len(media)==25
variant(.82,.17,.25,2.0e5,1)
variant(1.35,.61,.36,1.35e5,0)
variant(.69,.39,.28,8.4e4,1)
# Four unseen functional forms, two matched pairs. All use 0 <= h <= .60.
ks=[16,24,25,26,17,17,27,27]
def smooth(x):
    u=np.clip(x,0.,1.)
    return u*u*(3.-2.*u)
def hidden(i,n):
    if i==0:return .48*n**1.7/(4.1**1.7+n**1.7)
    if i==1:return .05+.36*np.exp(-.5*(np.log(n/3.6)/.64)**2)
    if i==2:return .43/(1+(n/2.7)**2.4)+.11*n/(7+n)
    if i==3:return .04+.32*n/(1.1+n)+.13*np.sin(2*np.log(1+n))**2
    if i in (4,5):return .07+.04*n/(n+3)+.45*(i==5)*smooth((n-1.98)/1.95)
    if i in (6,7):return .08+.035*n/(n+5)+.4*(i==7)*smooth((1.56-n)/1.16)
    raise KeyError(i)
# New coil, passive ring and azimuths in mm, degrees. Compare full 3D fields.
geo53=[make((31,48,65,82),36,31,45,81,15,(148,17)),
       make((27,43,59,75,91),42,29,40,79,14,(31,157))]
grids={'C':(14,9,24,5,5),'M':(18,12,32,6,9),'H':(22,15,40,7,14),
       'U':(18,12,32,6,12),'V':(26,18,48,8,16)}
probe={'L':(base,7.5),'B':(base,17.),'O':(physics.outer,17.),'R':(physics.outer,7.5),'I':(physics.inner,17.)}
I5=[7.,8.5,10.,13.,17.]
out=Path('data');out.mkdir(exist_ok=True)
@lru_cache(None)
def getop(name):
    if name in ('ax','ax2','ax3'):return physics.op(name)
    return refb.makeop(grids[name])
def forward(k,fun,d,I,name,tol=8.e-9):
    setup(k)
    em=getop(name)
    model49.emop=lambda g:em
    physics.fac52=lambda n:1.-fun(n)
    exec(patched52(chk),physics.__dict__)
    fn=exact(k,'53',False)
    run=fn.__closure__[list(fn.__code__.co_freevars).index('fn')].cell_contents
    ns=dict(run.__globals__);exec(patched52(raw),ns)
    for alpha in [.79,.5,.32]:
        try:
            x,z=ns["compute"](media[k][:2],d,I,"53",tol=tol,relax=alpha)
            if not max(z[1:6])<1e-6:raise RuntimeError(z)
            return x,z
        except Exception as exc:msg=repr(exc)
    raise RuntimeError((k,d,I,name,msg))
def axis(job):
    i,p=job
    d,I=probe[p]
    t=process_time()
    x,z=forward(ks[i],lambda n:hidden(i,n),d,I,'ax3',1.e-10)
    sec=process_time()-t
    np.savez_compressed(out/f'ax{i}{p}.npz',x=x,z=z)
    return [i,ks[i],p,sec,x[0].min(),x[0].max(),max(z[1:6])]
if __name__=='__main__':
    with Pool(6) as pool:
        y=pool.map(axis,product(range(len(ks)),probe),chunksize=1)
    a=pd.DataFrame(y,columns="i k p cpu lo hi res".split())
    a.to_csv(out/'axis.csv',index=False)
    print(a.round(5).to_string(index=False))
