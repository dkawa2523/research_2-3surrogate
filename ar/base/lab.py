from mxplan import *
from time import process_time as clock
import sys
ph=m.physics;rt=m.model49.rt;fl=m.model49.flight
G='M'
# pressure independent precursor; media[17] sets wall probability and collision law
def begin():
    m.setup(17)
    m.setup=lambda k:m.exact.cache_clear()
    ph.Argon.wallmul=lambda self,mesh:wall
    @lru_cache(None)
    def flightP(mesh,i,P):
        rt.operator.cache_clear()
        return fl.Flight(mesh,i,3)
    fl.operator=lambda mesh,i:flightP(mesh,i,ph.Pgas)
    update(3.,.32)
def update(P,a,fn=None):
    global wall
    wall=a;ph.Pgas=P;ph.gas=ph.Argon(P,0,0)
    rt.alpha0=ph.gas.Ng*rt.wav**2*rt.A*3/(8*np.pi**1.5*rt.width)
    ph.centre[3]=.245*3/P
    rt.t=(*rt.t[:3],ph.centre[3],.039)
    if fn is not None:
        v=fn.__globals__;v.update(gas=ph.gas,Pgas=P)
        v['groups'].__globals__['t']=rt.t
def ref(pt,g=G):
    i,h,P,a,D,S=pt
    update(P,a)
    em=m.getop(g);src=ext(g,h,D,S,0);old=em._circuit;em.last=None;em._circuit=lambda _:src
    try:
        x,z=m.forward(17,lambda n:loss(n,0.),coil(h),i,g,1.e-10)
        assert max(z[1:6])<2e-7 and z[7]<2e-8 and not em.failures
        v=polar(x[0]);return float(spec(v).real/v.mean()),z,v
    finally:em._circuit=old;em.last=None
# I,H,P,a,D,S. scale linear design to p, a, H, D; dimensionless I for interpolation
mid=np.array([11.5,31.,3.,.32,47.,0.])
half=np.array([4.,5.,.5,.10,2.5,4.])
if __name__=='__main__':
    begin()
    for z in [mid,mid-half*np.r_[1,-1,1,-1,1,0],mid+half,mid,[11,31,3,.32,46,3]]:
        tic=clock();j,res,v=ref(z);print(z,j,res.round(8),clock()-tic,flush=True)
axis=mid+half*np.vstack([np.zeros(6),np.eye(6)[:4],-np.eye(6)[:4]])
# unobserved cells in the input box
Iset=np.linspace(7.5,15.5,9)
sites=list(product([28.25,33.75],[2.70,3.30],[.26,.38],[45.65,48.35]))
def makequery(curr,gs=sites):
    return np.array([[i,*g,S]for g in gs for S in [0.,3.25]for i in curr])
queries=makequery(Iset)
def job(arg):
    g,j,pt=arg;f=raw/f'{g}{j:03d}.npz'
    if f.exists():return 'cached'
    t=clock()
    jv,w,v=ref(pt,g[0])
    np.savez(f,j=jv,diag=w,prof=v,pt=pt,cpu=clock()-t)
    return str(f)+' '+str(round(clock()-t,3))
