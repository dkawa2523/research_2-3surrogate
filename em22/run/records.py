"""A cylinder with 3 known layers, each sampling depth in [0,1].
Only the input encoder and evaluator use make.py."""
from observation import *
from scipy.special import jn_zeros
def system(n,tm=True):
    x=np.arange(1,n)/n;z=(np.arange(n)+.5)/n
    D=n*np.diff(np.pad(np.eye(n-1),((1,1),(0,0))),axis=0)
    if tm:
        l=jn_zeros(0,1)[0]
        B=np.column_stack((D,-l*np.eye(n)))
        w=1+.63*np.sin(2*np.pi*z+.49)
        return B.T@B/om,B.T@w
    l=jn_zeros(1,1)[0]
    return (D.T@D+l*l*np.eye(n-1))/om,np.sin(np.pi*x)
@lru_cache(None)
def info(tm):
    K,f=system(3*N,tm)
    return K,f
def profile(x,tm=True):
    K,f=info(tm)
    x=x.astype(complex)
    r=f+1j*(K@x)
    v=(r/x).real
    w=np.empty((6,N))
    # Padded value at z=0 is unused for transverse edges.
    w[:3,1:]=np.r_[0.,v[:3*N-1]].reshape(3,N)[:,1:]
    w[:3,0]=w[:3,1]
    w[3:]=v[3*N-1:].reshape(3,N) if tm else 2.
    return np.clip(w,1,18)
def reverse(w):
    y=w.copy()
    y[:3,1:]=w[:3,:0:-1];y[:3,0]=y[:3,1];y[3:]=w[3:,::-1]
    return y
def means(w):
    return np.r_[w[:3,1:].mean(1),w[3:].mean(1)]
def index(label):
    return label*N+np.arange(N)
def inflate(tags,w):
    return w.ravel()[tags]
