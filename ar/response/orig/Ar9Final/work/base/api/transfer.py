"""Axisymmetric archives to one-shot response. No reference solver imports."""
from fit import *
from solve35 import solve_bulk
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import eig
from scipy.fft import rfft,irfft

def sample(m,x):
    nz,nr=x.shape[:2]
    a=RegularGridInterpolator(((np.arange(nz)+.5)/nz,(np.arange(nr)+.5)/nr),x.reshape(nz,nr),bounds_error=False,fill_value=None)
    return a((m.z[:,None]/H,m.r[None,:]/R))
def axis(i,kind='data'):
    g=global_model(pressures[i])
    if kind=='analytic':
        em=Vacuum(Mesh(20,14,1),9,0)
        y,_=solve_bulk(em,g,Loops(dx=0.,ar=0.),10.,tol=1.e-7)
        return np.stack(y[:3])
    return np.load('axis.npy')[i,:3].astype(float)

def edge(m,a,b):
    # divergence of (a*value_i+b*value_j)
    i,j=m.i,m.j
    return sparse.coo_matrix((np.r_[a,b,-a,-b],(np.r_[i,i,j,j],np.r_[i,j,i,j])),shape=(m.v.size,)*2).toarray()
def transport(m,n,T,P,g,mm):
    # Eliminated temperature t and density ratio u. u=1, t=0 at reference power.
    V=m.v.ravel();n=n.ravel();T=T.ravel();P=P.ravel()
    i,j=m.i,m.j;D=g.D;k=g.chi;w=m.g;wall=m.wall(D).ravel()
    iz,q,dq=g.energy(T);di=iz*(.59+17.44/T)/T
    z=D*w*n[i]*n[j]
    A=edge(m,z,-z)
    a=1.25*(T[i]+T[j])*D
    b=.5*k*(T[i]-T[j])
    B=edge(m,w*n[i]*(a+b),w*n[j]*(-a+b))
    power=P*V/(e*scale)
    B+=np.diag(power-B.sum(1))
    c=1.25*D*(n[i]-n[j]);d=.5*k*(n[i]+n[j])
    K=edge(m,w*(c+d),w*(c-d))+np.diag((escape*wall+V*dq)*n)
    C=[];S=[]
    for ell in mm:
        az=V*np.tile((ell/m.r)**2,m.nz)
        G=(A+np.diag(az*D*n*n))/(V*n*n*di)[:,None]
        L=B+np.diag(az*2.5*D*n*T)+(K+np.diag(az*k*n))@G
        H=np.linalg.solve(L,np.diag(V/(e*scale)))
        C.append(H);S.append(G@H)
    return np.stack(C),np.stack(S)
class Modal:
    def __init__(self,i,kind='data',grid='F',record=None,skip=False,known=None):
        m=self.m=solver(grid).mesh;self.em=em=solver(grid)
        a=axis(i,kind) if record is None else record;ma=Mesh(m.nr,m.nz,1)
        o=Mesh(a.shape[2],a.shape[1],1)
        n,T,P=[sample(m,x) for x in a]
        # normalize the tiny quadrature difference in total power
        P*=np.sum(o.v*a[2])/np.sum(ma.v[:,:,0]*P)
        g=global_model(pressures[i]); self.g=g if known is None else known
        self.n=n[...,None];self.T=T[...,None];self.P=P[...,None];self.W=np.sum(o.v*a[2])
        self.rho=me*(self.g.collision(self.T)+1j*omega)/(scale*e**2*self.n)
        self.gamma=g.collision(self.T)/(g.collision(self.T)+1j*omega)*4.6/self.T**2
        if not skip:self.C,self.S=transport(ma,n,T,P,g,2*np.sin(pi*np.arange(m.nt//2+1)/m.nt)*m.nt/(2*pi))
        self.K=em.K;self.L=em.K*m.nz
        self.index=np.stack([(np.arange(m.nz)[:,None]*em.K+s+np.arange(em.nk)).ravel() for _,_,_,s in em.info])
        # profile resistivity and inductance share independent azimuthal blocks
        self.vec=[];self.poles=[]
        for j,ix in enumerate(self.index):
            if j>1 and j%2==0:
                self.vec.append(self.vec[-1]);self.poles.append(self.poles[-1]);continue
            X=em.A[:,ix[:em.nk]];Y=em.B[:,ix[:em.nk]]
            w=(self.rho*m.area/m.dz).reshape(m.nz,-1)
            Z=sparse.block_diag(list(X.T@(w[:,:,None]*X)+Y.T@(w[:,:,None]*Y))).toarray()
            E=1j*omega*em.ind[np.ix_(ix,ix)]
            lam,V=eig(E,Z)
            V/=np.sqrt((V*(Z@V)).sum(0))
            self.vec.append(V);self.poles.append(lam)
        self.vec=np.array(self.vec);self.poles=np.array(self.poles)
    def tr(self,Y):
        m=self.m
        y=rfft(Y,axis=2).reshape(-1,len(self.C)).T
        def apply(M):
            a=(M@y[:,:,None])[:,:,0].T.reshape(*m.shape[:2],-1)
            return irfft(a,n=m.nt,axis=2)
        return apply(self.C),apply(self.S)
    def proj(self,x):return (self.vec.transpose(0,2,1)@x[self.index][...,None])[...,0]
    def back(self,y):
        out=np.empty(self.L,complex)
        out[self.index]=(self.vec@y[...,None])[...,0]
        return out
    def fields(self,v):
        c=self.back(v).reshape(self.m.nz,-1)/self.m.dz
        return np.stack([(c@z.T).reshape(self.m.shape) for z in (self.em.A,self.em.B)])
    def force(self,J):
        m=self.m
        x=sum((j*m.area).reshape(m.nz,-1)@a for j,a in zip(J,(self.em.A,self.em.B)))
        return self.proj(x.ravel())
    def setup(self,d):
        em=self.em
        h=sum(em.loop(a,d.dx,d.zc,0.) for a in d.radii)
        if not d.ar:return self.proj(h),np.zeros_like(self.poles),0.,0.
        g=em.loop(d.ar,d.dr,d.zr,d.phi)
        k=em.k;r=np.hypot(d.dx-d.dr*np.cos(d.phi),d.dr*np.sin(d.phi))
        M=mu*pi*d.ar*em.dk*np.sum(jv(1,k*d.ar)*jv(0,k*r)*np.exp(-k*abs(d.zr-d.zc))*sum(a*jv(1,k*a) for a in d.radii))
        Z=resistance(d.ar,d.wire)+1j*omega*mu*d.ar*(np.log(8*d.ar/d.wire)-2)
        return self.proj(h),self.proj(g),M,-1j*omega/Z
    def load(self,ext,I,target=None,freeze=False,eta=1.):
        h,g,M,a=ext
        def rf(s):
            D=s/(1+s*self.poles)
            b=-1j*omega*D
            Q=a/(1-a*(g*g*b).sum())
            Ir=Q*(M+(g*h*b).sum())
            v=b*(h+Ir*g)
            W=.5*(1j*omega*((v*h).sum()+M*Ir)).real-.5*(0 if a==0 else (-1j*omega/a).real)*abs(Ir)**2
            return W,v,D,Q
        if freeze:s=1.
        elif target:s=target/self.W
        else:
            func=lambda s:rf(s)[0]*I**2/s**(1/eta)/self.W-1
            s=brentq(func,1.e-5 if eta==1 else .18,80.,xtol=1e-10)
        W,v,D,Q=rf(s)
        J=self.fields(v*(I if not target else np.sqrt(target/W)))
        def scatter(voltage):
            x=D*self.force(voltage)
            return self.fields(x-1j*omega*D*g*Q*(g*x).sum())
        return s,J,scatter
    def predict(self,d,I,target=None,ablation='',diagnose=False):
        s,J,sc=self.load(self.setup(d),I,target,ablation=='fixed')
        z=self.rho/s;P=.5*z.real*(abs(J)**2).sum(0)
        def move(power):
            if ablation=='sectors':
                v=power.reshape(-1,self.m.nt)
                return [(M[0]@v).reshape(self.m.shape) for M in (self.C,self.S)]
            return self.tr(power)
        u,t=move(P/s)
        if ablation in ('scalar','fixed'):
            n=np.broadcast_to(s*self.n,self.m.shape) if ablation=='fixed' else s*self.n*u
            return np.stack([P,n])
        if ablation=='project':
            u=u.mean(axis=-1,keepdims=True)
            t=t.mean(axis=-1,keepdims=True)
        if u.min()<=0 or np.min(self.T+t)<=0:
            raise ValueError('nonphysical transport response')
        z1=me*(self.g.collision(self.T+t)+1j*omega)/(scale*e**2*s*self.n*u)
        # Split the exact integral equation into (1+r) times a normalized current.
        r=(z-z1)/(z+z1)
        B=2*sc(z*r*J)-r*J
        J1=(1+r)*(J+B)
        out=.5*z1.real*(abs(J1)**2).sum(0)
        if target:out*=target/np.sum(out*self.m.v)
        n=s*self.n*move(out/s)[0]
        if n.min()<=0:raise ValueError('nonphysical output')
        y=np.stack([out,n])
        if diagnose:
            return y,(s,J,z,P,u,t,z1,r,B,J1,sc)
        return y
