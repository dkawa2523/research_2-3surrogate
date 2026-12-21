from forward import *
from records import *
from relaxer import relax
def load_tridiag():
    so=Path(__file__).with_name('slab.so').resolve()
    cpp=so.with_suffix('.cpp')
    if not so.exists() or so.stat().st_mtime<cpp.stat().st_mtime:
        tmp=so.with_suffix('.tmp'+str(os.getpid()))
        subprocess.run(['g++','-std=c++17','-march=native','-ffast-math','-fPIC','-O3','-shared',str(cpp),'-o',str(tmp)],check=True)
        tmp.replace(so)
    fun=ct.CDLL(str(so)).tridiag
    fun.restype=None
    fun.argtypes=[ct.c_int,ct.c_int,ct.c_double,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    return fun
tri=load_tridiag()
K2=geom(N)[2]**2
def layer(b,p,tail=0):
    hh=np.empty((N,N,N),complex)
    assert p.dtype==float and p.flags.c_contiguous
    tri(N,b,om,K2.ctypes.data,p.ctypes.data,hh.ctypes.data)
    if tail:
        L=spatial.setup(N)[2][:,:tail]
        hh[:tail,:tail]-=(hh[:tail,:tail]@L)@L.T
    return hh
def inputs(i):
    J,b,L=layout(i)
    return J,b,index(L)
def low20(n,F,S,tol):
    M=tensor(S,*matrices(n)[2:])-1.
    plan=spatial.setup(n)[0];G=symbol(n)
    V=np.empty((3,n,n,n),complex);B=np.zeros_like(V)
    B[:len(F)]=F;L=M.clip(0.)
    it=spatial._lib.run(plan,B.ctypes.data,L.ctypes.data,G.ctypes.data,tol,160,V.ctypes.data)
    if it<0:raise ArithmeticError('COCG breakdown')
    return prolong(n,V)
def data(A,c,obs='both'):
    if obs=='ideal':return profile(A['tm'][c])
    if obs=='tm':return profile(A['tm3'][c])
    w=profile(A['te3'][c],False)
    if obs=='te':return w
    w[3:]=profile(A['tm3'][c])[3:]
    if obs=='reverse':return reverse(w)
    if obs=='avg':return np.repeat(means(w)[:,None],N,axis=1)
    if obs=='axial':w[:3]=means(w)[:3,None]
    if obs=='plane':w[3:]=means(w)[3:,None]
    return w
def solve20(inp,w,cfg):
    J,b,tags=inp
    kind,n,s,m,tol=cfg
    S=inflate(tags,w)
    if kind=='C':W=low20(n,drive(n,J,b),S,tol)
    else:
        tail=n if kind in ('L','M') else 0
        p=w[0]
        if kind in ('L','D'):p=np.full(N,p[1:].mean())
        Y=plane(J,layer(b,p,tail))
        F=drive(n,J,b) if tail else restrict(n,(S[:2]-p)*Y)
        W=low20(n,F,S,tol)
        W[:2]+=Y
    if m>0:relax(W,S,spatial.current(N,J,b),m)
    if s:project(W,S,s)
    if m<0:relax(W,S,spatial.current(N,J,b),-m)
    return W,S
def pred(inp,A,c,cfg,obs='both'):
    W,S=solve20(inp,data(A,c,obs),cfg)
    return power(W,S)
def currentfirst(inp,w,cfg):
    J,b,tags=inp
    pre,n,s,m,tol=cfg
    S=inflate(tags,w);p=w[0]
    Y=np.zeros_like(S,dtype=complex);Y[:2]=plane(J,layer(b,p))
    I=Y[:2]*p
    project(Y,S,pre)
    F=S*Y;F[:2]-=I
    W=low20(n,restrict(n,F),S,tol)
    W+=Y
    if s:project(W,S,s)
    if m:relax(W,S,spatial.current(N,J,b),m)
    return W,S
# Single fine-to-coarse residual step. In the hierarchical version only the ORDER
# of current balancing is changed. Integer "pre" is part of a fixed sweep budget.
def field(inp,w,t):
    k,n,pre,s,m,tol=t
    if k in ['C','L','D','M','X']:
        return solve20(inp,w,(k,n,s,-m,tol))
    J,b,tags=inp;S=inflate(tags,w)
    if k=='B':p=w[0]
    elif k=='V':p=np.full(N,w[0,1:].mean())
    elif k=='F':p=np.full(N,2.)
    else:raise ValueError(k)
    Y=np.zeros_like(S,dtype=complex);Y[:2]=plane(J,layer(b,p))
    background=p*Y[:2]
    if pre:project(Y,S,pre)
    F=S*Y;F[:2]-=background
    W=low20(n,restrict(n,F),S,tol)
    W+=Y
    if s:project(W,S,s)
    if m:relax(W,S,spatial.current(N,J,b),m)
    return W,S
def predict(inp,A,c,t,obs='both'):
    E,S=field(inp,data(A,c,obs),t)
    return power(E,S)
