"""24^3 PEC box. Bottom d layers conduct, upper gap is a perfect insulator in
magnetoquasistatics. All quantities are dimensionless. Air may be gauged.
Tangential edges 1..d (top receives half weight), vertical edges 0..d-1.
Arrays order component, height, x, y. At k=0 conventions on padded zeros do not matter."""
from model import np,norm,pd,Pool,geom,cfg,om,Path,lru_cache,freeze,check,perf_counter_ns
from scipy.special import jn_zeros
def grid(n=24,d=8):
    return Slab(n,d)
class Slab:
    def __init__(self,n,d):
        self.n=n;self.d=d
        k=geom(n)[0]
        self.k=k
        self.r=R=np.hypot(k[:,None],k[None,:])
        self.x=np.divide(k[:,None],R,out=np.zeros_like(R),where=R!=0)
        self.y=np.divide(k[None,:],R,out=np.zeros_like(R),where=R!=0)
        a=np.arange(n)
        self.C=np.cos(np.pi*(a[:,None]+.5)*a/n)*np.sqrt(2/n);self.C[:,0]/=np.sqrt(2)
        self.S=np.sin(np.pi*a[:,None]*a/n)*np.sqrt(2/n)
        self.theta=2*np.arcsinh(R/(2*n))
        self.h=np.ones(d);self.h[-1]=.5
        self.D=n*(np.eye(d)-np.eye(d,k=-1))
        self.skin=n*n*(1-self.lift(d+1))
        self.rr,self.uc=np.unique(R,return_inverse=True);self.uc=self.uc.reshape(n,n)
    def lift(self,j):
        n,d=self.n,self.d
        return np.divide(np.sinh((n-j)*self.theta),np.sinh((n-d)*self.theta),out=np.full_like(self.theta,(n-j)/(n-d)),where=self.theta>0)
    def hf(self,v,inv=False):
        o=np.empty_like(v)
        for j in range(len(v)):
            a,b=(self.C if j==0 else self.S),(self.C if j==1 else self.S)
            o[j]=(a@v[j])@b.T if inv else (a.T@v[j])@b
        return o
    def source(self,J,b):
        f=np.zeros((3,self.d,self.n,self.n),complex)
        f[:2,-1]=-self.n*J*self.lift(b)
        assert norm(self.x*f[0]+self.y*f[1])<1e-12*norm(f)
        return f
    def blocks(self,p,s):
        # diagonalize in horizontal directions, one transverse and one longitudinal-vertical block
        D=self.D;r=self.rr;n=self.n;d=self.d
        theta=2*np.arcsinh(r/(2*n))
        ext=n*n*(1-np.divide(np.sinh((n-d-1)*theta),np.sinh((n-d)*theta),out=np.full_like(r,(n-d-1)/(n-d)),where=theta>0))
        xy=np.diag(p*self.h)-1j*(D.T@D)/om
        T=xy-1j*r[:,None,None]**2*np.eye(d)/om
        T[:,-1,-1]-=1j*ext/om
        L=np.zeros((len(r),2*d,2*d),complex)
        L[:,:d,:d]=xy
        L[:,d:,d:]=np.diag(s)-1j*r[:,None,None]**2*np.eye(d)/om
        L[:,d:,:d]=1j*r[:,None,None]*D/om
        L[:,:d,d:]=L[:,d:,:d].transpose(0,2,1)
        return T,L
    def mv(self,x,S):
        # Physical currents + independent modal form of curl-curl and air surface admittance
        u=self.hf(x);k=self.k; r=self.r
        a=self.x*u[0]+self.y*u[1]
        out=np.empty_like(x)
        for i,ki in enumerate([self.x,self.y]):
            v=u[i];t=v-ki*a
            z=np.diff(v,axis=0,prepend=0)*self.n-ki*r*u[2]
            out[i]=-np.diff(z,axis=0,append=0)*self.n+r*r*t
            out[i,-1]+=self.skin*t[-1]
        out[2]=r*r*u[2]-r*np.diff(a,axis=0,prepend=0)*self.n
        return S*x-1j/om*self.hf(out,True)
    def power(self,E,S):
        n=self.n
        a=.5*abs(E)**2*S
        b=(a[0]+np.roll(a[0],-1,axis=2)+a[1]+np.roll(a[1],-1,axis=1))*.5
        c=b*.5;c[-1]=b[-1];c[1:]+=b[:-1]*.5
        if len(E)==3:
            z=.5*(a[2]+np.roll(a[2],-1,axis=2))
            c+=.5*(z+np.roll(z,-1,axis=1))
        return c
    def weights(self):
        n=self.n;d=self.d
        z,x,y=np.ogrid[:d,:n,:n]
        return {k:np.broadcast_to(w,(d,n,n)).astype(float) for k,w in [('all',1),('left',x<n//2),('front',y<n//2),('lower',z<d//2)]}
    def testdiv(self,U,p,w):
        # B* averages weights over cells touching an edge. Half top mass included.
        v=w.copy();v[:-1]=.5*(w[1:]+w[:-1])
        q=[.5*(v+np.roll(v,1,axis=2-i)) for i in range(2)]
        I=U[:2]*np.stack(q)*(p*self.h)[None,:,None,None]
        d=np.diff(I[0],axis=1)[:,:,1:]+np.diff(I[1],axis=2)[:,1:,:]
        return norm(d)/norm(I)
class Green:
    """Exact resolvent of a layered interior (modal matrices reusable within a calibration)."""
    def __init__(self,g,p,s):
        self.g=g;self.p=p;self.s=s
        self.B=np.stack([p*g.h,p*g.h,s])[:,:,None,None]
        T,L=g.blocks(p,s)
        self.T=np.linalg.inv(T)[g.uc].reshape(-1,g.d,g.d)
        self.L=np.linalg.inv(L)[g.uc].reshape(-1,2*g.d,2*g.d)
    def incident(self,J,b):
        g=self.g
        return g.hf(-g.n*(self.T[:,:,-1].T.reshape(g.d,g.n,g.n)*g.lift(b))*J[:,None],True)
    def apply(self,v):
        g=self.g
        u=g.hf(v);x=g.x;y=g.y;d=g.d
        a=-y*u[0]+x*u[1];b=x*u[0]+y*u[1]
        z=np.vstack((b,u[2] if len(v)==3 else np.zeros_like(b)))
        def mult(m,w):
            return np.einsum('qij,jq->iq',m,w.reshape(len(w),-1)).reshape(w.shape)
        t=mult(self.T,a);s=mult(self.L,z)
        return g.hf(np.stack([x*s[:d]-y*t,y*s[:d]+x*t,s[d:]]),True)
def ref(G,J,b,S,tol=1e-10):
    g=G.g
    U=G.incident(J,b)
    rhs=g.hf(g.source(J,b),True)
    X=np.zeros_like(S,dtype=complex);X[:2]=U
    # Preconditioned GMRES on the physical residual independent of C++ performance kernels
    from scipy.sparse.linalg import gmres,LinearOperator
    shape=S.shape;sz=S.size;A=S-G.B
    def mv(x):return x+G.apply(A*x.reshape(shape)).ravel()
    op=LinearOperator((sz,sz),mv,dtype=complex)
    y,code=gmres(op,X.ravel(),rtol=tol,atol=0,restart=34,maxiter=15)
    assert code==0
    E=y.reshape(shape)
    res=norm(g.mv(E,S)-rhs)/norm(rhs)
    assert res<1.e-7,res
    return E,res
