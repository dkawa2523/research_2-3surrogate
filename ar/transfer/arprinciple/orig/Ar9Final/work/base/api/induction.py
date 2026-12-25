"""Magnetoquasistatic free-space sheet-current Galerkin solver. Peak phasors."""
from bulk import *
from scipy.special import jn_zeros,jv,jvp
from scipy.linalg import solve
@dataclass(frozen=True)
class Loops:
    radii:tuple=(.056,.079,.102)
    dx:float=.026
    zc:float=.030
    ar:float=.047
    dr:float=.078
    zr:float=.015
    phi:float=0.
    wire:float=.0025
def resistance(a,w):return a/w*np.sqrt(omega*mu/(2*5.8e7))
class Vacuum:
    def __init__(self,mesh,nk,mmax):
        self.mesh=mesh;self.nk=nk;self.mmax=mmax
        nr,nz,nt=mesh.nr,mesh.nz,mesh.nt
        r=mesh.r[:,None];theta=mesh.t[None,:]
        assert mmax==0 or nt>=2*mmax+1
        self.K=nk*(2*mmax+1);L=self.K*nz
        radial=[];tangent=[];self.info=[]
        # dimensionless Hankel integration over kR
        xx=np.arange(1,3000)*.15;self.k=k=xx/R;self.dk=.15/R
        t=k*mesh.dz
        avg=-np.expm1(-t)/t
        self.kz=np.array([2*(t+np.expm1(-t))/t**2]+[np.exp(-(a-1)*t)*avg**2 for a in range(1,nz)])
        self.kz1=np.exp(-k[None,:]*np.arange(nz)[:,None]*mesh.dz)*avg
        z=abs(np.arange(nz)[:,None]-np.arange(nz)[None,:])
        self.ind=np.zeros((L,L))
        for m in range(mmax+1):
            alpha=jn_zeros(m,nk)
            F=np.sqrt(2)*R*xx[None,:]*jv(m,xx)[None,:]/(alpha[:,None]**2-xx[None,:]**2)
            M=mu/2*self.dk*((self.kz[:,None,:]*F[None])@F.T)
            for typ in range(2 if m else 1):
                def ang(t,m=m,typ=typ):
                    if m==0:return 1/np.sqrt(2*pi),0.
                    return (-1.)**typ*(np.cos(m*t) if typ==0 else -np.sin(m*t))/np.sqrt(pi),(-m*np.sin(m*t) if typ==0 else m*np.cos(m*t))/np.sqrt(pi)
                val,dval=ang(theta)
                start=len(tangent);idx=(np.arange(nz)[:,None]*self.K+start+np.arange(nk)).ravel()
                self.ind[np.ix_(idx,idx)]=M[z].transpose(0,2,1,3).reshape(nz*nk,nz*nk)
                for a in alpha:
                    normf=np.sqrt(2)/R/jv(m+1,a)
                    u=r*a/R
                    radial.append(np.broadcast_to(normf*jv(m,u)/u*dval,(nr,nt)))
                    tangent.append(np.broadcast_to(-normf*jvp(m,u)*val,(nr,nt)))
                self.info.append((m,ang,F,start))
        self.A=np.stack(radial,axis=2).reshape(nr*nt,-1)
        self.B=np.stack(tangent,axis=2).reshape(nr*nt,-1)
        self.slices=(np.arange(nz)[:,None,None]*self.K+np.arange(self.K)[None,:,None],np.arange(nz)[:,None,None]*self.K+np.arange(self.K)[None,None,:])
    @lru_cache(300)
    def loop(self,a,offset,z,phi):
        k=self.k;mesh=self.mesh
        r=np.zeros((mesh.nz,self.K))
        base=mu/2*self.dk*2*pi*a*jv(1,k*a)*np.exp(-k*z)
        for m,ang,F,start in self.info:
            q=base*jv(m,k*offset)*ang(phi)[0]
            r[:,start:start+self.nk]=(q*self.kz1)@F.T
        return r.ravel()
    @lru_cache(120)
    def setup(self,d):
        # passive circuit analytically eliminated from plasma equations
        k=self.k
        h=sum(self.loop(a,d.dx,d.zc,0.) for a in d.radii)
        if d.ar==0:return 1j*omega*self.ind,-1j*omega*h,0.,0.,np.zeros_like(h),h
        g=self.loop(d.ar,d.dr,d.zr,d.phi)
        r=np.hypot(d.dx-d.dr*np.cos(d.phi),d.dr*np.sin(d.phi))
        M=mu*pi*d.ar*self.dk*np.sum(jv(1,k*d.ar)*jv(0,k*r)*np.exp(-k*abs(d.zr-d.zc))*sum(a*jv(1,k*a) for a in d.radii))
        Z=resistance(d.ar,d.wire)+1j*omega*mu*d.ar*(np.log(8*d.ar/d.wire)-2)
        a=-1j*omega/Z
        return 1j*omega*(self.ind+a*np.outer(g,g)),-1j*omega*(h+a*M*g),a,M,g,h
    def field(self,n,T,gas,d,I):
        Z0,rhs,a,M,g,h=self.setup(d)
        mesh=self.mesh
        rho=me*(gas.collision(T)+1j*omega)/(scale*e**2*n)
        w=rho.reshape(mesh.nz,-1)*mesh.area.ravel()/mesh.dz
        A,B=self.A,self.B
        L=Z0.copy()
        L[self.slices]+=A.T@(w[:,:,None]*A)+B.T@(w[:,:,None]*B)
        c=solve(L,rhs*I,assume_a='sym',check_finite=False)
        Ir=a*(M*I+g@c)
        z=c.reshape(mesh.nz,-1)/mesh.dz
        jr=(z@A.T).reshape(mesh.shape);jp=(z@B.T).reshape(mesh.shape)
        P=rho.real*(np.abs(jr)**2+np.abs(jp)**2)*.5
        pr=.5*resistance(d.ar,d.wire)*abs(Ir)**2
        pin=.5*I*(1j*omega*(h@c+M*Ir)).real
        return P,jr,jp,Ir,pr,pin
