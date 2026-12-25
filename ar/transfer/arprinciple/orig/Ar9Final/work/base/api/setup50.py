"""Install each medium before construction of all solvers."""
from predictb import *
import medium,response38,induction
nu0=medium.Argon.collision
nu1=response38.Law.collision
mult={13:1.,14:1.}
def variant(f=1.,gamma=.039,a=.32,q=31000.,profile=1):
    mult[len(media)]=f
    media.append((0,.472,gamma,a,q,profile))
variant(gamma=.84,a=.065) #15
variant(q=500000.,profile=0) #16
variant(.55) #17
variant(2.2) #18
variant(2.2,.84,.065,500000.,0) #19
variant(.32) #20
variant(3.5) #21
variant(.55,.84,.065,500000.,0) #22
variant(1.,.84,.065,500000.,0) #23
def setup(k):
    v=mult[k]
    medium.Argon.collision=lambda self,t:v*nu0(self,t)
    response38.Law.collision=lambda self,t:v*nu1(self,t)
    model49.exact.cache_clear()
    public(k)
    np.testing.assert_allclose(response38.Law(3.).collision(np.array([1.,3.])),physics.gas.collision(np.array([1.,3.])))
def attenuation(h):
    em=op('ax');m=em.mesh
    n,T,P=h[:3]
    Z,rhs=em.setup(base)[:2]
    rho=me*(physics.gas.collision(T)+1j*omega)/(physics.scale*e**2*n)
    w=rho.reshape(m.nz,-1)*m.area.ravel()/m.dz
    A,B=em.A,em.B
    R0=np.zeros_like(Z);R0[em.slices]=A.T@(w[:,:,None]*A)+B.T@(w[:,:,None]*B)
    def val(A):
        c=np.linalg.solve(A,rhs)
        return .5*(c.conj()@R0@c).real
    return val(R0+Z)/val(R0)
def observe(k):
    setup(k)
    try:
        if not Path(f"design49/rec{k}.npz").exists():acquire(k)
        l,f=inputs(k)
        n,T,P,u=f['h']
        a=op('ax').mesh
        nu=physics.gas.collision(T)
        b,q=estimate(f,l,'pair')
        v=[k,mult[k],*media[k][2:],(n*a.v).sum()/a.vol,(P*a.v).sum(),(nu*P*a.v).sum()/(P*a.v).sum()/omega,attenuation(f['h']),attenuation(f['a']),b,abs(q-model49.quench(a,k)).max()]
        print('AX',np.round(v,5),flush=True)
        return v
    except Exception as ex:print('not available',k,repr(ex),flush=True)
if __name__=='__main__':
    with Pool(3) as p:out=p.map(observe,list(mult))
    pd.DataFrame([x for x in out if x is not None],columns='k factor gamma a q profile n W nu_over_omega remain remain_low inferred_beta dq'.split()).to_csv('pre/axis.csv',index=False)
