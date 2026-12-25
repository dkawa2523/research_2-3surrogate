"""Alternative sheet-current RF solver. Polar polynomial stream functions.
The only imported physics here consists of SI constants and the chamber radius.
"""
import numpy as np
from scipy.special import eval_jacobi,jv
from scipy.linalg import toeplitz
from functools import lru_cache
from bulk import e,me,scale,omega,R,mu,pi

def ring_res(r,w):return r/w*np.sqrt(omega*mu/(2*58e6))
def mutual(d,n=176):
    # Neumann's line integral, uniform periodic quadrature on each circle.
    t=np.arange(n)*(2*pi/n); u=np.exp(1j*t)
    dot=(u[:,None]*u.conj()).real
    b=d.dr*np.exp(1j*d.phi)+d.ar*u
    z=(d.zc-d.zr)**2
    return mu*pi*d.ar*sum(a*np.mean(dot/np.sqrt(z+abs(d.dx+a*u[:,None]-b)**2)) for a in d.radii)

def Z(m,j,r):
    t=2*r**2-1
    p=eval_jacobi(j,0,m,t)
    d=0 if not j else (j+m+1)*2*r*eval_jacobi(j-1,1,m+1,t)
    return np.array((r**m*p,r**m*d+m*r**(m-1)*p))

class Poly:
    def __init__(self,mesh,nk,mmax,q=3,dk=.23,cap=550):
        self.mesh=m=mesh
        self.last=None;self.worst=0.
        self.nk=nk;self.lmax=mmax
        self.q=q
        x,w=np.polynomial.legendre.leggauss(q)
        r=((np.arange(m.nr)[:,None]+(1+x)*.5)/m.nr).ravel()
        self.a=(r*R**2*pi/(m.nt*m.nr))*np.tile(w,m.nr)
        self.v=(self.a.reshape(m.nr,q)/m.area[:,:1])[None,:,:,None]
        np.testing.assert_allclose(self.v.sum(2),1.,atol=1e-12)
        self.dr=[];self.ds=[];self.U=[];self.V=[];self.orders=[];self.phases=[]
        self.s=(np.arange(int(cap/dk))+.5)*dk
        self.k=self.s/R;self.dk=dk/R
        dzk=m.dz*self.k
        g=-np.expm1(-dzk)/dzk
        self.lto=np.exp(-np.arange(m.nz)[:,None]*dzk)*g
        layers=np.vstack((2*(1-g)/dzk,g*self.lto[:-1]))
        self.h=[];self.ind=[];self.mass=[]
        for i in range(mmax+1):
            j=np.arange(nk)
            a=i+2*j+2
            H=(R*(-1.)**j*np.sqrt(2*a))[:,None]*jv(a[:,None],self.s)/self.s
            self.h.append(H)
            M=(mu*.5*self.dk)*((H[None]*layers[:,None,:])@H.T)
            self.ind.append(M[toeplitz(np.arange(m.nz))].transpose(0,2,1,3).reshape(nk*m.nz,-1))
            f,d=np.moveaxis(np.array([(Z(i,l,r)-Z(i,l+1,r))/np.sqrt(2*a[l]) for l in j]),1,0)
            A=f/r/R;B=-d/R
            for ph in range(1 if i==0 else 2):
                self.orders.append(i);self.phases.append(ph)
                u,v=self.angles(i,ph,m.t)
                self.U.append(u);self.V.append(v)
                self.dr.append(A);self.ds.append(B)
                if ph==0:
                    self.mass.append((np.einsum('ir,jr->rij',A,A)*(v@v)+np.einsum('ir,jr->rij',B,B)*(u@u))*self.a[:,None,None])
        self.ind=1j*omega*np.array(self.ind)
        self.L=self.ind[self.orders]
        self.U,self.V,self.dr,self.ds=[np.array(f,dtype=complex) for f in (self.U,self.V,self.dr,self.ds)]
        self.mass=np.array(self.mass).reshape(mmax+1,m.nr,q,nk,nk).sum(2)
        self.orth=max(np.abs(self.mass.sum(1)-np.eye(nk)).ravel())
        self.kdiag=np.arange(m.nz*nk).reshape(m.nz,nk)
    @staticmethod
    def angles(i,ph,t):
        norm=1/np.sqrt(pi if i else 2*pi)
        y=i*t-ph*pi/2
        return norm*np.cos(y),-norm*i*np.sin(y)
    def loop(self,a,offset,z,phi):
        base=mu*pi*a*self.dk*jv(1,a*self.k)*np.exp(-z*self.k)
        ext=[]
        for l,ph in zip(self.orders,self.phases):
            u,v=self.angles(l,ph,phi)
            ext.append((self.lto*(base*jv(l,offset*self.k)*u))@self.h[l].T)
        return np.array(ext).ravel()
    @lru_cache(16)
    def drive(self,d):
        h=sum(self.loop(a,d.dx,d.zc,0.) for a in d.radii)
        g=self.loop(d.ar,d.dr,d.zr,d.phi)
        M=mutual(d)
        a=1/(1j*ring_res(d.ar,d.wire)/omega-mu*d.ar*(np.log(8*d.ar/d.wire)-2))
        return h,g,M,a
    def field(self,n,T,gas,d,I):
        m=self.mesh;K=self.nk
        rho=me*(gas.collision(T)+1j*omega)/(scale*e*e*n)
        h,g,M,a=self.drive(d)
        b=-1j*omega*I*(h+a*g*M)
        Z=self.ind.copy()
        x=self.kdiag
        Z[:,x[:,:,None],x[:,None,:]]+=((rho.mean(-1)/m.dz)@self.mass.reshape(self.lmax+1,m.nr,-1)).reshape(self.lmax+1,m.nz,K,K)
        inv=np.linalg.inv(Z)[self.orders]
        def pre(v):return (inv@v.reshape(len(self.U),-1,1)).ravel()
        def expand(c):
            d=c.reshape(len(self.U),m.nz,K)
            return [(d@B).reshape(len(self.U),-1).T@U for B,U in [(self.dr,self.V),(self.ds,self.U)]]
        wt=np.repeat(rho,self.q,axis=1)*self.a[None,:,None]/m.dz
        def mv(c):
            j,k=expand(c)
            def component(y,U,B):
                w=(y*wt.reshape(y.shape)).T
                return ((U@w).reshape(len(self.U),m.nz,-1)@B.swapaxes(1,2)).ravel()
            return ((self.L@c.reshape(len(self.U),-1,1)).ravel()+component(j,self.V,self.dr)
                   +component(k,self.U,self.ds)+1j*omega*a*(g@c)*g)
        c=self.last if self.last is not None else np.zeros_like(b)
        r=b-mv(c);norm=np.linalg.norm;stop=2e-11*norm(b)
        for it in range(100):
            if norm(r)<stop:break
            v=pre(r)
            z=v@r
            y=v if it==0 else v+z/old*y
            w=mv(y);step=z/(w@y);old=z
            c=c+step*y;r-=step*w
        residual=norm(b-mv(c))/norm(b)
        assert residual<1e-10,residual
        self.worst=max(self.worst,residual)
        self.last=c
        jr,jt=[z.reshape(m.nz,m.nr,self.q,m.nt)/m.dz for z in expand(c)]
        P=.5*rho.real*((abs(jr)**2+abs(jt)**2)*self.v).sum(2)
        Ir=a*(M*I+g@c)
        power=.5*I*(1j*omega*(h@c+M*Ir)).real
        loss=.5*ring_res(d.ar,d.wire)*abs(Ir)**2
        return P,None,None,Ir,loss,power
