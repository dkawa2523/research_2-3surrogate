import numpy as np
from angular import *
def ac(y):return y-y.mean(-1,keepdims=True)
def avg(y):
    w=np.arange(y.shape[-1])+.5
    return (y@w).mean(-1)/w.sum()
def norm2(y):return avg((np.abs(y)**2).mean(-1))
def norm(y):return np.sqrt(norm2(y))
def toM(y,bottom=False):
    z=bins(y.shape[-3],12,1) if not bottom else None
    i=bins(y.shape[-2],18,2)
    a=bins(y.shape[-1],32,1)
    v=i@(y@a.T)
    return v if bottom else np.einsum('ij,...jhk->...ihk',z,v)
def relative(q):return q/q.mean(-1,keepdims=True)-1.
def bottom(s,w):
    return gamma(s[:,0],s[:,1],w)[:,-1]
def inner(x,y):
    return (x*y).mean(-1)@weights(x.shape[-2])
def fsize(x):return np.sqrt(inner(x,x))
def normalized(j):
    return 100*ac(j)/(j.mean(-1)@weights(j.shape[-2]))[:,None,None]
def pairs(a):
    y=a.reshape((12,4,*a.shape[1:]))
    return [y[:,k:k+2].reshape(24,*a.shape[1:]) for k in (0,2)]
def measures(j):
    f=normalized(j);u=fsize(f);plus,minus=pairs(f)
    E=(plus+minus)/2;O=(plus-minus)/2
    w=inner(E,O);cos=w/fsize(E)/fsize(O)
    a,b=pairs(u)
    np.testing.assert_allclose(b*b-a*a,-4*w,atol=1e-10)
    return u,b-a,E,O,w,cos
def first(n):
    return 2*harmonic(n,1)
def phasecoef(a):
    # first angular harmonic; relative phases 0,90,180,270
    v=first(a)
    return np.fft.ifft(v.reshape(12,4,*v.shape[1:]),axis=1)
def combined(y):
    f=phasecoef(y)
    return np.stack([f[:,3],f[:,2]],axis=1)
def mixpower(v):
    return avg(abs(v)**2)
def jpair(E,O):return fsize(E-O)-fsize(E+O)
def lift2(c,kind):
    if kind=='eq':return lift(c,True)
    if kind=='polar':
        y=lift(c,True)
        w=np.repeat([1 if i==j else 2 for i,j in two],3)
        count=np.bincount(group)[group]
        y[58:76]*=(w*count/np.bincount(group,weights=w)[group])[:,None]
        return y
    if kind=='noCubic':
        y=lift(c).copy();y[58:76]=0.
        return y
    return lift(c)
def eval_model(c,x,w,kind='base'):
    if kind!='linear':
        y=predict(lift2(c,kind),x)
        return y,bottom(y,w)
    x0=x.copy();x0[:,4:7]=0
    base=decode(lift(c),x0)
    c1=np.zeros_like(lift(c));c1[31:58]=lift(c)[31:58]
    z=decode(c1,x)
    y=predict(lift(c),x0)
    n=y[:,0].copy();t=y[:,1].copy()
    y[:,0]*=1+z[:,0];y[:,1]*=1+.5*z[:,1]
    y[:,2]+=z[:,4]*amp(x)[:,None,None,None]**2
    y[:,3]+=np.exp(base[:,2])*z[:,2]+np.exp(base[:,3])*z[:,3]
    w0=w.mean(-1,keepdims=True)
    Tg=k*330/e
    D=1.6e-4*2.687e25*k*330/3*(t+Tg)
    A=1/(w0*np.sqrt(e*t/(39.948*u)));B=.05/12/D
    j=n/(A+B)*(1+z[:,0]+((A*.5+B*t/(t+Tg))*.5*z[:,1]+A*(w/w0-1))/(A+B))
    return y,j[:,-1]
