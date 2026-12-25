"""Fixed bank at central current, six nonuniform axisymmetric walls, scalable to other grids."""
from common import *
from functools import lru_cache
I=11.5
IDS=tuple(range(3,9))
M=18;T=32
S=np.array([1.,2.,1.,1.])[:,None,None]
def reduce(q):
    v=np.arange(18)+.5
    return np.sum(q*v,axis=(-1,-2),keepdims=True)/(v.sum()*12)
def calibrate(x,avg):
    return x+S*np.log(avg/reduce(np.exp(x/S)))
def center(idx,kind):
    with bank() as z:
        mid=z['x'][1];xt=z['x'][idx]
    avg=reduce(np.exp(xt/S))
    if kind=='center':return mid
    if kind=='exact':return xt
    X=calibrate(mid,avg)
    if kind=='mean':return X
    for i,f in enumerate('nThr'):
        if f in kind:X[i]=xt[i]
    return X
def bins(nold,nnew,p):
    x=np.linspace(0,1,nold+1)**p;y=np.linspace(0,1,nnew+1)**p
    return np.maximum(0,np.minimum(y[1:,None],x[1:])-np.maximum(y[:-1,None],x[:-1]))/np.diff(y)[:,None]
def wall0(idx,nz=12,nr=18):
    w=bank()['walls'][idx]-.32
    b=np.zeros((nz,nr))
    b[:,-1]=bins(12,nz,1)@w[:,-1]
    b[[0,-1]]=(bins(18,nr,2)@w[[0,-1]].T).T
    if nz==12 and nr==18:np.testing.assert_allclose(b,w,atol=1.e-14)
    return b+.32
def modes(z):
    s=np.clip((z/.1-1/12)*1.2,0,1)
    return np.stack([np.sin(np.pi*s)**2*np.cos(j*np.pi*s) for j in range(3)])
def Wmake(b,m,coef):
    w=np.broadcast_to(b[...,None],m.shape).copy()
    w[:,-1,:]+=.10*(np.array(coef)@modes(m.z))[:,None]*np.cos(m.t)
    assert w.min()>.035 and w.max()<.65
    return w
def G(n,temp,b):
    nz,nr=n.shape[:2]
    D=1.6e-4*2.687e25*k*330/3*(temp[-1]+k*330/e)
    return n[-1]/(1/((b[-1,:,None] if b.ndim==2 else b[-1])*np.sqrt(e*temp[-1]/(39.948*u)))+.05/nz/D)
def Q(x,b):
    return G(np.exp(x[0]),np.exp(.5*x[1]),b)
def measurements(g):
    w=weights(len(g))
    return np.array([g.mean(1)@w,100*np.sqrt(g.var(1)@w)/(g.mean(1)@w)])
def start(lab,idx,new=False):
    em,f=lab.rs.setup('M',0.,False);m=em.mesh
    b=wall0(idx)
    def call(X,actions):
        w=(W2 if new else Wmake)(b,m,actions[1:]);lab.update(3.,w,f)
        assert np.array_equal(lab.ph.gas.wallmul(m),w)
        em.last=None
        out=f(lab.media,replace(lab.coil(31.),dx=.003*actions[0]),I,'53',tol=2e-10,state=X)
        assert not em.failures
        return out
    return call,m,b
def shapes(z,nr=18):
    R=(np.arange(nr)+.5)/nr;D=np.zeros((3,len(z),nr))
    D[0,1:-1,-1]=modes(z)[0,1:-1]
    r=np.minimum(1.,R/(17/18))
    # Two radial profiles of bottom effective loss, zero at the axis and rim.
    D[1,-1,:]=np.sin(np.pi*r)
    D[2,-1,:]=np.sin(2*np.pi*r)
    D[:,-1,-1]=0.
    return D
def W2(b,m,coef):
    s=np.einsum('i,ijk->jk',coef,shapes(m.z,m.nr))
    w=b[...,None]+.10*s[...,None]*np.cos(m.t)
    assert w.min()>.032 and w.max()<.65, (w.min(),w.max(),coef)
    return w
