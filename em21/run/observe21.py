"""Recover only the original 2-D balance at the retained locations.
No access to the simulated profile, new 2-D or 3-D solve or test errors."""
from predict20 import *
@lru_cache(None)
def weights21(tm=True,degree=4,r=3):
    # Approximate samples needed for the *fine* operator by local interpolation
    # of retained samples, never across an interface (tangential E continuous).
    assert r%2==1
    n=3*N
    K,f=system(n*r,tm)
    x=np.arange(r-1,n*r-1,r)
    if tm:x=np.r_[x,n*r-1+np.arange(r//2,n*r,r)]
    H=np.zeros((len(f),len(x)))
    def fill(off,m,k,start):
        for j in range(m):
            t=(j+off)/r-off
            lo=max(min(int(np.floor(t-(k-1)*.5+.5)),N+(off==0)-k),0)
            pts=lo+np.arange(k)
            diff=pts[:,None]-pts[None,:]
            w=np.prod(np.where(np.eye(k,dtype=bool),1,(t-pts)[None,:]/(diff+np.eye(k))),1)
            ii=start+j;ind=pts+start//r if off else pts+(start+1)//r-1
            if off:ind=pts+n-1+(start-(n*r-1))//r
            if ii<0 or ii>=len(f):continue
            good=(ind>=0)&(ind<len(x) if off else ind<n-1)
            H[ii,ind[good]]=w[good]
    for j in range(3):
        fill(0,r*N,degree+1,j*N*r-1)
        if tm:fill(.5,r*N,degree,n*r-1+j*N*r)
    # At interfaces the native stencil belongs to two different materials.
    # Use only interior outputs. Boundary values of u are retained for interpolation.
    assert np.max(abs(H[x]-np.eye(len(x))))<1e-10
    return K[x]@H,f[x]
def recover21(rec,tm=True,degree=4):
    K,f=weights21(tm,degree)
    x=rec.astype(complex)
    v=((f+1j*(K@x))/x).real
    a=np.empty((6,N))
    a[:3,1:]=np.r_[0.,v[:3*N-1]].reshape(3,N)[:,1:]
    a[:3,0]=a[:3,1]
    a[3:]=v[3*N-1:].reshape(3,N) if tm else 2.
    return np.clip(a,1,18)
