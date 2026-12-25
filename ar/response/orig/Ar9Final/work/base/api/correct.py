"""Fixed-count corrections with the single on-axis Jacobian. No 3D linear solve."""
from response38 import *
from scipy.sparse import csr_matrix
class Correct(Predict):
    def __init__(self,p,rec,easy,steps=6,mode='all'):
        super().__init__(p,rec,easy,'response')
        b=self.b;o=self.op;m=o.m
        self.steps=steps
        x=self.x0=np.broadcast_to(b.x.reshape(3,m.nz,m.nr,1),(3,*m.shape))
        t=self.t=object.__new__(Balance)
        t.g=b.g;t.m=m;t.V=m.v.ravel()
        t.ws=t.wall(t.g.dm,np.sqrt(8*C.k*Tg/(pi*M))/4)
        expand=lambda z:np.repeat(z,m.nt)
        t.a=expand(b.a);t.q=expand(b.q)
        i,j=m.i,m.j
        t.G=sparse.csr_matrix((np.r_[np.ones(len(i)),-np.ones(len(i))],
              (np.r_[i,j],np.tile(np.arange(len(i)),2))),shape=(m.v.size,len(i)))
        self.diagnostics=[]
    def solve(self,r):
        b=self.b;y=rfft(r,axis=-1).reshape(3*b.N,-1)*r.shape[-1]
        z=np.empty_like(y)
        for j,L in enumerate(b.factors):
            v=L.solve(np.stack([y[:,j].real,y[:,j].imag],axis=-1))
            z[:,j]=v[:,0]+1j*v[:,1]
        return irfft(z.reshape(*r.shape[:-1],-1),n=r.shape[-1],axis=-1)
    def run(self,d,I):
        o=self.op;m=o.m;t=self.t
        try:s,J,sc=o.load(o.setup(d),I,eta=self.eta)
        except ValueError:s,J,sc=o.load(o.setup(d),I)
        z=o.rho/s
        x=self.x0.copy()
        x[0]*=s
        B=J
        hist=[]
        self.trace=[]
        for k in range(self.steps+1):
            n,T,v=x
            z1=me*(o.g.collision(T)+1j*omega)/(e**2*scale*n)
            r=(z-z1)/(z+z1)
            B1=J+2*sc(z*r*B)-r*B
            P=.5*z1.real*(abs((1+r)*B1)**2).sum(0)
            if k==self.steps:break
            R=t.fun(x.reshape(3,-1),t.a,self.quench(m,P)).reshape(x.shape)
            R[1]-=P*m.v/(e*scale)
            step=-self.solve(R)
            # Scale successive residuals by the observed local state.
            f=(step/self.x0).reshape(-1)
            self.trace.append(np.sqrt(f@f/f.size))
            proposed=x+step
            if hist:
                F=np.stack([h[0]-f for h in hist])
                weights=np.linalg.lstsq(F@F.T,-F@f,rcond=1.e-10)[0]
                xn=proposed+sum(w*(h[1]-proposed) for h,w in zip(hist,weights))
                Bn=B1+sum(w*(h[2]-B1) for h,w in zip(hist,weights))
            else:xn,Bn=proposed,B1
            hist.append((f,proposed,B1))
            if len(hist)>4:hist.pop(0)
            x=np.clip(xn,.35*x,2.5*x)
            B=Bn
        self.diagnostics.append(self.trace)
        return np.stack([P,x[0]])
