"""Transfer via the mean and one positive response. No identification of material classes."""
from heat import *
from scipy.linalg import cholesky,solve_triangular
def green(m,u):
    r=m[:-1]-m[1:]
    cumul=np.r_[1./u[0],1./u[0]+np.cumsum(r/(u[1:]*u[:-1]))]
    return (u[:,None]*u[None,:])*cumul[np.minimum.outer(np.arange(len(m)),np.arange(len(m)))]
def project(obs):
    raw,q,l=obs
    if abs(q[0]*q[1])==0:raise ValueError('no excitation')
    m,u=raw[:,0]/q[0],raw[:,1]/q[1]
    if min(m)<=0 or max(np.diff(m))>=0:raise ValueError('non-monotone mean')
    G=M(m)
    # Projection onto a convex set of passive temperature profiles
    c=nnls(G,m-u,maxiter=10*len(m))[0]
    v=m-G@c
    if c.sum()>=1 or np.min(v)<=0:raise ValueError('no positive candidate from projection')
    return m,v,l[1],c
def spectral(m,u,mu):
    D=cholesky(M(m),lower=True)
    C=solve_triangular(D,green(m,u),lower=True)
    C=solve_triangular(D,C.T,lower=True)
    d,V=eigh(.5*(C+C.T))
    if d.min()<=0 or d.max()>1+1.e-8:raise ValueError('inadmissible spectrum')
    return D@V,np.maximum(0.,1./d-1.)/mu
def model(obs,depth=0,r=6):
    m,v,mu,c=project(obs)
    Z,w=spectral(m,v,mu)
    nodes=np.r_[0.,np.geomspace(4.,24000.,r-1)]
    Q=np.linalg.qr(Z[depth,:,None]/(1.+w[:,None]*nodes))[0]
    d,U=eigh((Q.T*w)@Q)
    X=Z@Q@U
    return X*X[depth],lambda l:1/(1.+np.maximum(d,0.)[:,None]*l.ravel())
def greenall(Z,w,l,depth=0):
    return Z@(Z[depth,:,None]/(1.+w[:,None]*l.ravel()))
