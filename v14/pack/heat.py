"""Cell-integrated steady heat conduction. All lengths and properties are dimensionless."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
from scipy.linalg import eigh_tridiagonal, eigh, solve
from scipy.optimize import nnls
from scipy.ndimage import gaussian_filter
from scipy.fft import dctn,idctn
from functools import lru_cache
norm=np.linalg.norm
N=48
K=6
layer=np.repeat(np.arange(K),N//K)
B=np.eye(K)[layer]
def material(seed):
    rng=np.random.default_rng(222222+seed)
    r=np.exp(rng.uniform(-1.15,.6,K))
    a=np.exp(rng.uniform(-1.,1.,K))
    step=.20/N
    contact=rng.uniform(0,.038,K-1)
    rv=(r[layer[:-1]]+r[layer[1:]])*(step/2)
    rv[np.diff(layer)>0]+=contact
    R=np.r_[rv,rng.uniform(.035,.17)]
    return np.cumsum(R[::-1])[::-1],a[layer]*step
def M(m):
    return m[np.maximum.outer(np.arange(len(m)),np.arange(len(m)))]
def tri(m,a):
    c=1/(m-np.r_[m[1:],0.])
    return (c+np.r_[0.,c[:-1]])/a, -c[:-1]/np.sqrt(a[:-1]*a[1:])
@lru_cache(None)
def cyl(n=96):
    r=(np.arange(n)+.5)/n
    k=np.arange(1,n)*1.
    lam,V=eigh_tridiagonal(n*(np.r_[k,0]+np.r_[0,k])/r,-n*k/np.sqrt(r[1:]*r[:-1]))
    lam[0]=0.
    s=np.sqrt(2*r/n)
    return r,lam,V,s
def direct(m,a,la,depth=0):
    # Vectorized symmetric Thomas factorization and solve for a sheet at one depth
    c=1/(m-np.r_[m[1:],0.])
    diag=c+np.r_[0.,c[:-1]]
    D=diag[:,None]+a[:,None]*la.ravel()
    f=np.zeros_like(D);f[depth]=1
    for i in range(1,len(m)):
        v=c[i-1]/D[i-1];D[i]-=c[i-1]*v
        if i>depth:f[i]=f[i-1]*v
    f[-1]/=D[-1]
    for i in range(len(m)-2,-1,-1):
        f[i]+=c[i]*f[i+1];f[i]/=D[i]
    return f
def archive(seed,noise=0.,mode='white',strength=1.,profile='disk',mat=None):
    r,lam,V,s=cyl()
    if mat is None:mat=material(seed)
    q=np.where(r<.46,1.,.04) if profile=='disk' else .05+1.*(r>.65)
    q=(q*s*s).sum()+strength*(q-(q*s*s).sum())
    u=direct(*mat,lam)*(q*s@V)
    T=(u@V.T)/s
    e=np.random.default_rng(570+seed).normal(size=T.shape)
    if mode=='smooth':e=gaussian_filter(e,(1.65,4))
    return T+noise*norm(T*s)/norm(e*s)*e,q
def observe(rec,j=8):
    T,q=rec
    _,lam,V,s=cyl()
    w=s[:,None]*V[:,:j]
    return T@w,q@w,lam[:j]
def calibrate(obs,j=2,g=B):
    u,q,l=obs; m=u[:,0]/q[0]
    # signed modes: no division by a weak input Fourier coefficient
    if min(m)<=0 or max(np.diff(m))>=0:raise ValueError('nonmonotone')
    G=M(m)
    A=[];y=[]
    for i in range(1,j):
        # scaling by 1/l avoids magnifying higher-mode noise
        A.append(G@(u[:,i,None]*g))
        y.append((m*q[i]-u[:,i])/l[i])
    x,_=nnls(np.vstack(A),np.hstack(y))
    if min(x)<=0:raise ValueError('not positive')
    return m,g@x
def reduced(mat,depth=0,r=8):
    # Rational Krylov projection of the small 1-D network. No target 3D fields.
    m,a=mat;b=np.zeros(len(a));b[depth]=1.
    t,Q=eigh_tridiagonal(*tri(m,a))
    Q=Q/np.sqrt(a[:,None])
    # shifts based on predetermined target resolution range
    nodes=np.r_[0.,np.geomspace(4.,24000.,r-1)]
    U=Q@(Q[depth,:,None]/(t[:,None]+nodes))
    V=np.linalg.qr(np.sqrt(a[:,None])*U)[0]/np.sqrt(a[:,None])
    d=V-np.vstack([V[1:],np.zeros(r)])
    J=d.T@(d/(m-np.r_[m[1:],0.])[:,None])
    t,E=eigh(J)
    X=V@E
    return X*X[depth],lambda l:1./(t[:,None]+l.ravel())
def kernel(obs,alpha=1e-8,shift=10.):
    u,q,l=obs
    def C(la):
        # normalized half-line resolvent kernel
        b=l[:,None]+shift;v=la.ravel()+shift
        x=(v-b)/b
        out=np.ones_like(x)
        np.divide(np.log1p(x),x,out=out,where=x!=0.)
        return out/b
    k=q[:,None]*C(l)*q
    W=np.linalg.solve(k+alpha*np.eye(len(l)),u.T).T*q
    return W,C
def ft(v):return dctn(v,axes=(-2,-1),norm='ortho',workers=1)
def it(v):return idctn(v,axes=(-2,-1),norm='ortho',workers=1)
def apply(f,l,h):
    X,W=f
    return X@it((W(l)*ft(h).ravel()).reshape((-1,)+h.shape)).reshape((X.shape[1],-1))
def full(mat,l,h,depth=0):
    return it((direct(*mat,l,depth)*ft(h).ravel()).reshape((-1,)+h.shape)).reshape((len(mat[0]),-1))
def geo(w,d,n=80,k=64):
    x=(np.arange(n)+.5)/n
    y=(np.arange(k)+.5)/k
    eig=lambda nn,ww:(2*nn/ww*np.sin(np.pi*np.arange(nn)/(2*nn)))**2
    return eig(n,w)[:,None]+eig(k,d),x[:,None],y[None,:]
def err(t,u):
    e=t-u
    return [norm(e)/norm(u),norm(e-e.mean(1,keepdims=True))/norm(u-u.mean(1,keepdims=True)),norm(e[0])/norm(u[0]),norm(e[-1])/norm(u[-1]),abs(t.max()-u.max())/u.max()]
