"""Follow-up only. Angular linear response about meridional state, no nonlinear
material fields on a 3D mesh. Analytic products of harmonics."""
from closure import *
from transfer import Modal
p=Pgas
from pathlib import Path
from scipy.special import jv
from time import process_time as cpu
def products(L):
 # u[0]=1/sqrt(2pi); u[1:]=cos/sin /sqrt(pi); <u_i u_j> in each sector
 F=np.zeros((2*L+1,2*L+1),complex)
 F[0,L]=1/np.sqrt(2*pi)
 for k in range(1,L+1):
    F[2*k-1,L+k]=F[2*k-1,L-k]=.5/np.sqrt(pi)
    F[2*k,L+k]=-.5j/np.sqrt(pi);F[2*k,L-k]=.5j/np.sqrt(pi)
 k=np.arange(-L,L+1);n=k[:,None]+k[None,:]
 mean=np.exp(1j*(np.arange(8)+.5)[:,None,None]*np.pi/4*n)*np.sinc(n/8)
 return (F@mean@F.T).real
@lru_cache(2)
def tables(L):
 # exact trig quadrature, not an angular plasma grid
 phi=np.arange(6*L+1)*2*pi/(6*L+1)
 k=np.arange(1,2*L+1)[:,None]
 U=np.vstack([np.ones(len(phi))/np.sqrt(2),np.stack([np.cos(k*phi),np.sin(k*phi)],axis=1).reshape(4*L,-1)])/np.sqrt(pi)
 n=2*L+1
 prod=np.einsum('it,jt,kt->kij',U[:n],U[:n],U)*(2*pi/len(phi))
 prod[abs(prod)<1e-12]=0
 return prod
def perturb(op,x,U,rho,P0,z,q,D,g,Q,steps=1):
    m=op.m; V=m.v[...,0]
    n,T,u=x
    b=Local(m,np.stack([n,T,P0,u])[...,None],op.b.t)
    L=op.o.em.mmax;N=2*L+1
    b.maps(np.arange(L+1))
    G=tables(L)
    # exact angular integration in the finite basis
    W=m.v[...,0]*(m.z[:,None]<H/3)
    mask=W*(m.r[None,:]<R/2);mask/=mask.sum()
    def prod(t):
        return np.einsum('kmn,cmzr,cnzr->kzr',G,t,U.conj(),optimize=True)
    def sector(t):
        M0=np.einsum('cmzr,cnzr,zr->mn',t,U.conj(),mask,optimize=True).real
        sect=np.einsum('smn,mn->s',op.avg,M0)
        whole=((t*U.conj()).real.sum((0,1))*W).sum()/(W.sum()*2*pi)
        return np.r_[sect,whole]
    rfac=.5*rho.real
    initial=prod(U).real*rfac
    drive=initial.copy()
    slope=1.609+.1236*np.log(T)-.3513*np.log(T)**2
    nu=op.o.g.collision(T)
    deriv=slope*nu/(nu+1j*omega)
    base=sector(rfac*U);out=[base]
    r=(z-rho)/(z+rho)
    for iteration in range(steps):
        delta=np.zeros_like(drive[:N],complex)
        for k in range(1,L+1):
            sl=slice(2*k-1,2*k+1)
            force=drive[sl]*V/(e*scale)
            y=np.zeros((3*b.N,2));y[b.N:2*b.N]=force.reshape(2,-1).T
            sol=b.factors[k].solve(y).T.reshape(2,3,m.nz,m.nr)
            delta[sl]=rho*(-sol[:,0]/n+deriv*sol[:,1]/T)
        stress=np.einsum('kmn,kzr,cnzr->cmzr',G[:N],delta,U,optimize=True)
        # J'=-Z(rho)^{-1} Proj(delta rho J), approximated by five
        # preconditioned voltage reflections with frozen meridional base.
        F=-stress
        def prop(f):
            A=D*op.force(f)
            return op.field(A-1j*omega*D*g*Q*(g*A).sum())
        J0=prop(F);B=J0
        for j in range(5):B=J0+2*prop(z*r*B)-r*B
        dJ=(1+r)*B
        vheat=.5*np.einsum('kmn,kzr,cnzr->cmzr',G[:N],delta.real,U,optimize=True)+rho.real*dJ
        out.append(base+sector(vheat))
        drive=initial+prod(vheat).real
    return np.stack(out)

class Probe:
 def __init__(self,rec,t):
    op=self.o=Modal(0,grid='F',record=rec[:3],skip=True,known=Argon(p,0,0))
    em=op.em;self.m=m=Mesh(18,12,1)
    self.b=b=Local(m,rec,t).maps([0])
    # angular basis used for Galerkin quadrature only; never form a 3D real field
    A=em.A.reshape(m.nr,-1,em.K);B=em.B.reshape(m.nr,-1,em.K)
    nn=2*em.mmax+1
    U=np.array([np.broadcast_to(fn(em.mesh.t)[0],em.mesh.t.shape) for _,fn,_,_ in em.info])
    self.B=np.stack([(B[:,:,s:s+em.nk].transpose(0,2,1)@U[k])*2*pi/em.mesh.nt for k,(_,fn,_,s) in enumerate(em.info)])
    ix=np.arange(nn);ix[1::2]+=1;ix[2::2]-=1;self.ix=ix
    self.A=np.stack([(A[:,:,s:s+em.nk].transpose(0,2,1)@U[ix[k]])*2*pi/em.mesh.nt for k,(_,fn,_,s) in enumerate(em.info)])
    self.avg=products(em.mmax)
    yn,_=b.apply(rec[2]);self.eta=(yn*m.v).sum()/(rec[0]*m.v).sum()
    self.x0=b.x.reshape(3,m.nz,m.nr)
 def field(self,u):
    c=(self.o.vec@u[...,None]).reshape(len(u),self.m.nz,-1)/self.m.dz
    return np.stack([(c@self.A.transpose(0,2,1))[self.ix],c@self.B.transpose(0,2,1)])
 def force(self,t):
    w=self.m.area[:,0]/(2*pi)
    c=((t[0,self.ix]*w)@self.A+(t[1]*w)@self.B).reshape(len(self.ix),-1)
    return (self.o.vec.transpose(0,2,1)@c[...,None])[...,0]
 def predict(self,d,I,steps=12):
    o=self.o;b=self.b;m=self.m;V=m.v[...,0]
    h,g,M0,ar=o.setup(d)
    def rf(s):
        D=s/(1+s*o.poles);z=-1j*omega*D;Q=ar/(1-ar*(g*g*z).sum())
        Ir=Q*(M0+(g*h*z).sum())
        v=z*(h+Ir*g)
        W=.5*(1j*omega*((v*h).sum()+M0*Ir)).real-.5*(-1j*omega/ar).real*abs(Ir)**2
        return W,v,D,Q
    fun=lambda s:rf(s)[0]*I**2/s**(1/self.eta)/o.W-1
    try:s=brentq(fun,.005,80.)
    except ValueError:
        fun=lambda s:rf(s)[0]*I**2/s/o.W-1
        s=brentq(fun,1.e-6,80.)
    W,v,D,Q=rf(s)
    J=self.field(v*I);z=o.rho[...,0]/s;B=J
    x=self.x0.copy();x[0]*=s;hist=[]
    for step in range(steps+1):
        n,T,u=x
        rho=me*(o.g.collision(T)+1j*omega)/(e**2*scale*n)
        r=(z-rho)/(z+rho)
        H=D*self.force(z*r*B)
        C1=J+2*self.field(H-1j*omega*D*g*Q*(g*H).sum())-r*B
        U=(1+r)*C1
        P0=.5*rho.real*(abs(U)**2).sum((0,1))/(2*pi)
        q=0
        if step==steps: break
        R=b.fun(x.reshape(3,-1),b.a,q)
        R[1]-=(P0*V).ravel()/(e*scale)
        dx=-b.factors[0].solve(R.ravel()).reshape(x.shape)
        f=(dx/self.x0).ravel();y=x+dx
        if hist:
            F=np.array([h[0]-f for h in hist])
            c=np.linalg.lstsq(F@F.T,-F@f,rcond=1.e-10)[0]
            xn=y+sum(t*(h[1]-y) for t,h in zip(c,hist))
            Bn=C1+sum(t*(h[2]-C1) for t,h in zip(c,hist))
        else:xn,Bn=y,C1
        hist.append((f,y,C1));hist=hist[-4:]
        x=np.clip(xn,.35*x,2.5*x);B=Bn
    # sector power integral uses only a Gram matrix of radial coefficients
    mean=V*(m.z[:,None]<.1/3)
    mask=mean*(m.r[None,:]<.075);mask/=mask.sum()
    gram=np.einsum('cmzr,cnzr,zr->mn',U,U.conj(),mask*.5*rho.real,optimize=True).real
    y=np.r_[np.einsum('smn,mn->s',self.avg,gram),(P0*mean).sum()/mean.sum()]
    self.last=(s,P0.mean(),np.linalg.norm(hist[-1][0])/np.sqrt(x.size),q)
    return perturb(self,x,U,rho,P0,z,q,D,g,Q,steps=2)
