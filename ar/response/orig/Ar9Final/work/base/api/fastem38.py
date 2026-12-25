"""Same free-space Galerkin equations as Vacuum, solved by preconditioned COCG."""
import numpy as np
from scipy.special import jv
from induction import Vacuum, omega, e, me, mu, scale, pi, resistance

class FastEM(Vacuum):
    """Plane-current Maxwell block with per-azimuth inductance and no dense global solve.

    Only the preconditioner averages resistivity in azimuth. The linear residual
    includes its full 3D variation and passive-circuit coupling. The transpose
    products of complex-symmetric COCG do not take a complex conjugate.
    """
    def __init__(self,mesh,nk,mmax):
        super().__init__(mesh,nk,mmax)
        m=mesh
        self.nh=2*mmax+1
        self.width=m.nz*nk
        ra=[];rb=[];ta=[];tb=[];mats=[];inds=[]
        for ell,fn,_,s in self.info:
            u,v=fn(m.t)
            v=np.broadcast_to(v,m.t.shape)
            u=np.broadcast_to(u,m.t.shape)
            def radial(A,ang):
                if not np.any(ang):
                    return np.zeros((nk,m.nr))
                i=np.abs(ang).argmax()
                return A.reshape(m.nr,m.nt,-1)[:,i,s:s+nk].T/ang[i]
            ra.append(radial(self.A,v)); rb.append(radial(self.B,u))
            ta.append(v);tb.append(u)
            if s==0 or s//nk%2:
                mats.append(np.einsum('ir,jr->rij',ra[-1],ra[-1])*(v@v)
                          + np.einsum('ir,jr->rij',rb[-1],rb[-1])*(u@u))
                ix=(np.arange(m.nz)[:,None]*self.K+s+np.arange(nk)).ravel()
                inds.append(1j*omega*self.ind[np.ix_(ix,ix)])
        self.ra,self.rb,self.ta,self.tb=[np.ascontiguousarray(x,complex) for x in (ra,rb,ta,tb)]
        self.mass=np.ascontiguousarray(mats,dtype=complex).reshape(mmax+1,m.nr,-1)
        self.indm=np.asarray(inds)
        self.indices=(np.arange(self.nh)+1)//2
        self.ind3=self.indm[self.indices]
        self.ix=(np.arange(m.nz)[:,None]*nk+np.arange(nk)).ravel()
        ix=self.ix.reshape(m.nz,nk)
        self.zblock=(slice(None),ix[:,:,None],ix[:,None,:])
        self.last=None
        self.failures=0
        self.niter=0
        self.key=None

    def _circuit(self,d):
        if d==self.key:
            return self.ext
        k=self.k
        h=sum(self.loop(a,d.dx,d.zc,0.) for a in d.radii)
        if d.ar:
            g=self.loop(d.ar,d.dr,d.zr,d.phi)
            r=np.hypot(d.dx-d.dr*np.cos(d.phi),d.dr*np.sin(d.phi))
            M=mu*pi*d.ar*self.dk*np.sum(jv(1,k*d.ar)*jv(0,k*r)*np.exp(-k*abs(d.zr-d.zc))*sum(jv(1,k*a)*a for a in d.radii))
            a=-1j*omega/(resistance(d.ar,d.wire)+1j*omega*mu*d.ar*(np.log(8*d.ar/d.wire)-2))
        else:
            g=np.zeros_like(h);M=a=0.
        def perm(v):
            return v.reshape(self.mesh.nz,self.nh,-1).transpose(1,0,2).astype(complex).ravel()
        self.key=d
        self.ext=(a,M,perm(g),perm(h))
        self.last=None
        return self.ext

    def field(self,n,T,gas,d,I):
        a,M,g,h=self._circuit(d)
        m=self.mesh
        rho=me*(gas.collision(T)+1j*omega)/(scale*e**2*n)
        w=rho*m.area/m.dz
        b=-1j*omega*I*(h+a*M*g)
        # Independent solves for modes m and -m share the same inverse.
        Z=self.indm.copy()
        Z[self.zblock]+=(w.mean(-1)@self.mass).reshape(self.mmax+1,m.nz,self.nk,self.nk)
        inv=np.linalg.inv(Z)[self.indices]
        nh=self.nh
        def pre(v):
            return (inv@v.reshape(nh,-1,1)).ravel()
        def space(c):
            c=c.reshape(nh,m.nz,self.nk)
            return [(c@A).reshape(nh,-1).T@B for A,B in ((self.ra,self.ta),(self.rb,self.tb))]
        def mv(c):
            u,v=space(c)
            wt=w.reshape(-1,m.nt)
            y=(self.ind3@c.reshape(nh,-1,1)).ravel()
            q=(self.ta@(u*wt).T).reshape(nh,m.nz,m.nr)@self.ra.transpose(0,2,1)
            q+=(self.tb@(v*wt).T).reshape(nh,m.nz,m.nr)@self.rb.transpose(0,2,1)
            return y+q.ravel()+(1j*omega*a*(g@c))*g
        c=self.last
        if c is None:
            c=0.
            r=b
        else:
            r=b-mv(c)
        tol=2.e-12*np.linalg.norm(b)
        for it in range(100):
            if np.linalg.norm(r)<tol:
                break
            z=pre(r)
            rhoK=z@r
            p=z if it==0 else z+(rhoK/old)*p
            Ap=mv(p)
            alpha=rhoK/(p@Ap)
            c=c+alpha*p
            r=r-alpha*Ap
            old=rhoK
        self.niter=it
        if not (np.linalg.norm(mv(c)-b)<tol*2):
            self.last=None
            self.failures+=1
            return super().field(n,T,gas,d,I)
        self.last=c
        Ir=a*(M*I+g@c)
        jr,jp=(q.reshape(m.shape)/m.dz for q in space(c))
        P=.5*rho.real*(np.abs(jr)**2+np.abs(jp)**2)
        pr=.5*resistance(d.ar,d.wire)*abs(Ir)**2
        pin=.5*I*(1j*omega*(h@c+M*Ir)).real
        return P,jr,jp,Ir,pr,pin
