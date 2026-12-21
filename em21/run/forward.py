from observation import *
import spatial
@lru_cache(None)
def matrices(n):
    _,C,S,_=spatial.setup(n);_,A,B,_=spatial.setup(N)
    pc=(A[:,:n]@C.T)*np.sqrt(N/n)
    ps=(B[:,:n]@S.T)*np.sqrt(N/n)
    pc[abs(pc)<1e-14]=0;ps[abs(ps)<1e-14]=0
    # average piecewise constant physical edge samples over coarse cells
    def avg(off):
        centers=(np.arange(n)+off)/n
        edge=(np.arange(N)+off)/N
        area=np.maximum(0,np.minimum(centers[:,None]+.5/n,edge+.5/N)-np.maximum(centers[:,None]-.5/n,edge-.5/N))
        return area/area.sum(axis=1)[:,None]
    return pc,ps,avg(.5),avg(0.)
def tensor(X,C,S):
    # batched tensor-product maps. Real/imaginary handled together.
    o=C.shape[0];n=C.shape[1]
    out=np.empty((len(X),o,o,o),dtype=X.dtype)
    for j,x in enumerate(X):
        a,b,c=(C if i==j else S for i in range(3))
        # expand smallest axes first; same generic code for restriction
        x=(a@x.reshape(n,-1)).reshape(o,n,n)
        out[j]=(b@x)@c.T
    return out
def prolong(n,V):
    return tensor(V,*matrices(n)[:2])
def restrict(n,W):
    C,S=matrices(n)[:2]
    return tensor(W,C.T,S.T)*(n/N)**3
def plane(J,H):
    _,A,B,_=spatial.setup(N)
    # contract the two horizontal axes at each depth
    X=J[:,:,:,None]*H
    V=np.empty_like(X)
    for i,(a,b) in enumerate(((A,B),(B,A))):
        V[i]=(a@(b@X[i]).reshape(N,-1)).reshape(N,N,N)
    return V
def drive(n,J,b,fd=False):
    _,C,S,_=spatial.setup(n);Q=J[:,:n,:n]
    if fd:
        k=geom(n)[0];r=k[:,None]**2+k[None,:]**2;r[0,0]=1
        v=(Q[0]*k[:,None]+Q[1]*k[None,:])/r
        Q=Q-np.stack((v*k[:,None],v*k[None,:]))
    Z=np.empty((2,n,n),dtype=J.dtype)
    Z[0]=C@Q[0]@S.T;Z[1]=S@Q[1]@C.T
    return Z[:,:,:,None]*(matrices(n)[1][b]*(n*n/N))
import ctypes as ct,subprocess
def load_charge():
    so=Path(__file__).with_name('charge.so').resolve()
    cpp=so.with_suffix('.cpp')
    if not so.exists() or so.stat().st_mtime<cpp.stat().st_mtime:
        tmp=so.with_suffix('.tmp'+str(os.getpid()))
        subprocess.run(['g++','-std=c++17','-march=native','-ffast-math','-fPIC','-O3','-shared',str(cpp),'-o',str(tmp)],check=True)
        tmp.replace(so)
    fun=ct.CDLL(str(so)).conserve
    fun.restype=None
    fun.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_double]
    return fun
conserve=load_charge()
def project(X,S,steps=5):
    assert X.flags.c_contiguous and X.shape==(3,N,N,N) and X.dtype==complex
    assert S.flags.c_contiguous and S.shape==X.shape and S.dtype==float
    conserve(N,X.ctypes.data,S.ctypes.data,S[2].ctypes.data,steps,1.5)
    return X

@lru_cache(None)
def symbol(n):
    return np.ascontiguousarray(spatial.green(N)[:,:n,:n,:n]*(N/n)**3)
@lru_cache(None)
def prep(b):
    r=geom(N)[2];k=geom(N)[0]
    V=spatial.setup(N)[2]
    return V,V[b],(r*r)[:,:,None]+k*k
def transfer(b,p):
    V,y,t=prep(b)
    return ((-1j*om*N*y)/(t+1j*om*p))@V.T
@lru_cache(256)
def table(b,p,tail):
    H=transfer(b,p)
    if tail:
        H=H.copy()
        S=spatial.setup(N)[2][:,:tail]
        H[:tail,:tail]-=(H[:tail,:tail]@S)@S.T
    return H
def low(n,F,S):
    M=tensor(S,*matrices(n)[2:])-1.
    assert M.min()>-1.e-9
    plan=spatial.setup(n)[0];G=symbol(n)
    V=np.empty((3,n,n,n),complex);B=np.zeros_like(V)
    B[:len(F)]=F;L=M.clip(0.)
    it=spatial._lib.run(plan,B.ctypes.data,L.ctypes.data,G.ctypes.data,1.e-3,160,V.ctypes.data)
    if it<0:raise ArithmeticError('COCG breakdown')
    return prolong(n,V)
def estimate(kind,n,J,b,tags,props,cold=False):
    S=props[tags]
    if kind in ('delta','rawdelta','lift'):
        tail=n if kind=='lift' else 0
        if cold:table.cache_clear()
        Y=plane(J,table(b,props[0],tail))
        if kind=='lift':F=drive(n,J,b)
        else:F=restrict(n,(S[:2]-props[0])*Y)
        W=low(n,F,S)
        W[:2]+=Y
    else:W=low(n,drive(n,J,b),S)
    if kind in ('charge','lift','delta'):project(W,S)
    return W
def stamp(X):return hashlib.sha256(np.round(X,10).tobytes()).hexdigest()[:20]
def models():
    for method in ['TE','TM']:
        for k in ['band','charge','rawdelta','lift','delta']:
            for n in [8,10,12,14]:yield method,k,n
    for n in [10,12]:yield 'prior','delta',n
    for n in [8,10,12]:yield "single","delta",n
def pilot():
    d=dict(np.load('observations.npz'))
    for k in ('band','charge','rawdelta','lift','delta'):
        for n in [8,10,12,14]:
            ms=[]
            for i in range(8):
                J,b,L=layout(i)
                p=identify(d,i,'TM')
                estimate(k,n,J,b,L,p)
                t=perf_counter_ns();X=estimate(k,n,J,b,L,p);ms.append((perf_counter_ns()-t)/1.e6)
            print(k,n,np.median(ms))
if __name__=='__main__':pilot()
