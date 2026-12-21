from slab22 import *
from observe21 import recover21,profile
import ctypes as ct,os,subprocess
def load():
    cpp=Path(__file__).with_name('modal22.cpp').resolve()
    so=cpp.with_suffix('.so')
    if not so.exists() or so.stat().st_mtime<cpp.stat().st_mtime:
        t=so.with_suffix('.tmp'+str(os.getpid()))
        subprocess.run(['g++','-shared','-std=c++17','-O3','-ffast-math','-march=native','-fPIC',str(cpp),'-o',str(t)],check=True)
        t.replace(so)
    c=ct.CDLL(str(so));p=ct.c_void_p
    for k,types in [('factors',[p]*5),('inverse',[ct.c_int]+[p]*4),('lift',[p]*2),('fold',[p]*2)]:
        fn=getattr(c,k);fn.restype=None;fn.argtypes=types
    return c
lib=load()
g=grid();n=g.n;d=g.d
def lift(x):
    x=np.ascontiguousarray(x,dtype=complex)
    assert x.shape==(2,d,n,n)
    j=np.zeros((3,d,n,n),complex);j[:2]=x
    lib.lift(x.ctypes.data,j[2].ctypes.data)
    return j
def fold(v):
    v=np.ascontiguousarray(v,dtype=complex)
    assert v.shape==(3,d,n,n)
    a=v[:2].copy()
    lib.fold(v[2].ctypes.data,a.ctypes.data)
    return a
class Layer:
    def __init__(self,p,s):
        self.B=np.stack([p*g.h,p*g.h,s])[:,:,None,None].copy(order='C')
        self.fac=np.empty((n*n,6*d),complex)
        lib.factors(g.r.ctypes.data,g.skin.ctypes.data,self.B.ctypes.data,self.B[2].ctypes.data,self.fac.ctypes.data)
    def inv(self,h):
        assert h.flags.c_contiguous and h.dtype==complex and h.shape[1:]==(d,n,n) and len(h) in (2,3)
        lib.inverse(len(h),g.x.ctypes.data,g.y.ctypes.data,self.fac.ctypes.data,h.ctypes.data)
        return g.hf(h,True)
    def source(self,J,b):
        f=np.zeros((2,d,n,n),complex);f[:,-1]=-n*J*g.lift(b)
        return self.inv(f)
    def G(self,v):return self.inv(g.hf(np.ascontiguousarray(v)))
    def H(self,v):
        a=self.B[:len(v)]
        return a*(v-self.G(a*v))
def krylov(mv,u,steps):
    # Fixed work, Arnoldi with modified Gram-Schmidt, least-squares residual.
    if not steps:return u.copy()
    beta=norm(u)
    y=u.ravel()/beta
    V=np.empty((steps,u.size),complex)
    A=np.zeros((steps+1,steps),complex)
    for k in range(steps):
        V[k]=y
        z=mv(y.reshape(u.shape)).ravel()
        for j in range(k+1):
            A[j,k]=np.vdot(V[j],z);z-=A[j,k]*V[j]
        A[k+1,k]=norm(z)
        if abs(A[k+1,k])<1e-14:break
        y=z/A[k+1,k]
    rhs=np.zeros(k+2,complex);rhs[0]=beta
    coeff=np.linalg.lstsq(A[:k+2,:k+1],rhs,rcond=None)[0]
    return (coeff@V[:k+1]).reshape(u.shape)
def solve22(S,L,J,b,kind,m):
    U=L.source(J,b);B=L.B
    if kind=='T': # background plus horizontal transverse first variation
        a=g.hf((S[:2]-B[:2])*U)
        grad=g.x*a[0]+g.y*a[1]
        a[0]-=g.x*grad;a[1]-=g.y*grad
        v=L.inv(a)
        return g.power(U-v,S[:2])-g.power(v,S[:2])
    if kind=='first':
        v=L.G((S[:2]-B[:2])*U)
        return g.power(U-v,S[:2])-g.power(v,S[:2])
    if kind=='bg':return g.power(U,S[:2])
    if kind=='E':
        u=np.zeros_like(S,dtype=complex);u[:2]=U
        E=krylov(lambda y:y+L.G((S-B)*y),u,m)
        return g.power(E,S)
    inv=1/S;delta=1/B-inv
    rhs=B[:2]*U
    if kind=='J2':
        mv=lambda y:y-L.H(fold(delta*lift(y)))
        j=lift(krylov(mv,rhs,m))
    else:
        a=np.zeros_like(S,dtype=complex);a[:2]=rhs
        if kind=='J3':mv=lambda y:y-L.H(delta*y)
        elif kind=='Jlift':mv=lambda y:y-lift(L.H(fold(delta*y)))
        else:raise KeyError(kind)
        j=krylov(mv,a,m)
    return g.power(j,inv)
