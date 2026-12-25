"""Richer model for 2D observations and 3D checks. Includes transport of an effective excited population."""
from solve35 import *
from scipy.sparse.linalg import LinearOperator,cg
from scipy.optimize import brentq
from functools import partial
from dataclasses import dataclass
@dataclass(frozen=True)
class Argon:
    p:float
    wall_id:int
    lifetime_id:int
    def wallmul(self,m):
        # effective diffusion-limited loss speed, dimensionless
        r=m.r[None,:,None]/R
        z=m.z[:,None,None]/H
        top=np.exp(-((r-.36)/.34)**2)*np.exp(-z/.28)
        edge=np.exp(-((r-.91)/.35)**2)*np.exp(-((z-.66)/.43)**2)
        return .5*np.exp(1.35*self.wall_id*(top-edge))
    def quench(self,m):
        r=m.r[None,:,None]/R
        z=m.z[:,None,None]/H
        return 18000.*np.exp(self.lifetime_id*1.65*(np.cos(np.pi*r)*.65+np.cos(np.pi*z)*.35))

    @property
    def Ng(self):return self.p/(C.k*Tg)
    @property
    def dm(self):return 1.6/self.p
    def collision(self,T):
        u=np.log(T)
        return self.Ng*2.336e-14*T**1.609*np.exp(.0618*u*u-.1171*u**3)
    def rates(self,T):return nominal(self.p).rates(T)
def graph(m,coef,diag):
    i,j=m.i,m.j
    return sparse.csr_matrix((np.r_[coef,coef,-coef,-coef,diag.ravel()],(np.r_[i,j,i,j,np.arange(diag.size)],np.r_[i,j,j,i,np.arange(diag.size)])),shape=(diag.size,diag.size))
def lin(m,L,rhs,weight,shift,guess,tol):
    w=np.sqrt(weight)
    def pre(x):return (m.inverse(x.reshape(m.shape)/w,0,shift)/w).ravel()
    x,info=cg(L,rhs.ravel(),x0=guess.ravel(),M=LinearOperator(L.shape,matvec=pre,dtype=float),rtol=tol,atol=0,maxiter=150)
    if info:raise RuntimeError(('CG',info))
    return x.reshape(m.shape)
def wall(m,D,v):
    return m.wallr/(1/v+.5*m.dr/D)+m.wallz/(1/v+.5*m.dz/D)
def transport(m,T,gas):
    a=nominal(gas.p)
    D=a.D*(T+C.k*Tg/e)/(T0+C.k*Tg/e)
    chi=2.5*e*T/(me*gas.collision(T))
    W=wall(m,D,gas.wallmul(m)*np.sqrt(e*T/M))
    return D,chi,W
def face(m,q):
    u=q.ravel()
    return .5*(u[m.i]+u[m.j])
def solve_star(m,n,T,gas,v0,tol):
    iz,ex=gas.rates(T)
    dm=gas.dm
    sink=gas.quench(m)+scale*n*(2.e-13+2.05e-13*np.exp(-4.95/T))
    walls=wall(m,dm,np.sqrt(8*C.k*Tg/(pi*M))/4.)
    prod=m.v*n*ex
    v=v0
    for _ in range(3):
        # Newton correction for excited-state pooling
        q=2*scale*6.2e-16*v
        L=graph(m,dm*m.g,walls+m.v*(sink+2*q))
        v=lin(m,L,prod+m.v*q*v,dm,(walls.sum()/m.vol+np.mean(sink))/dm,v,max(tol,1e-11))
        if norm(v-v0)<tol*norm(v):break
        v0=v
    assert v.min()>0
    return v,walls
def rates(gas,T,n,u):
    iz,ex=gas.rates(T)
    step=scale*u*2.05e-13*np.exp(-4.95/T)
    ret=scale*u*2.e-13
    pool=scale*6.2e-16*u**2
    # Energy in pooling products in excess of the threshold is credited to electrons.
    el=3*me/M*(T-C.k*Tg/e)*gas.collision(T)
    src=n*(iz+step)+pool
    q=n*(15.76*iz+11.55*(ex-ret)+4.21*step+el)-pool*7.34
    dq=n*(15.76*iz*(.59+17.44/T)+11.55*ex*(.33+12.78/T)+4.21*step*4.95/T)/T
    return src,q,dq
def energy_step(m,gas,T,n,u,P,conduct,wr,F,tol):
    power=P*m.v/(e*scale)
    i,j=m.i,m.j
    B=graph(m,conduct,escape*wr)
    weight=n*transport(m,T,gas)[1]
    for step in range(12):
        z=T.ravel()
        src,q,dq=rates(gas,T,n,u)
        conv=m.div(1.25*(z[i]+z[j])*F)
        r=power-m.v*q-conv-(B@z).reshape(T.shape)
        if norm(r)<tol*norm(power):break
        L=B+sparse.diags((m.v*dq).ravel())
        shift=(np.sum(m.v*dq)+np.sum(wr)*escape)/np.sum(m.v*weight)
        dt=lin(m,L,r,weight,shift,np.zeros_like(T),.003)
        T=T+np.clip(dt,-.25*T,.35*T)
    return T
def evaluate(m,gas,n,T,u,P):
    D,K,W=transport(m,T,gas)
    F=face(m,D)*m.faces(n)
    Q=face(m,K*n)*m.faces(T)+2.5*face(m,T)*F
    w=n*W
    src,loss,_=rates(gas,T,n,u)
    s=m.v*src
    re=m.div(F)+w-s
    p=P*m.v/(e*scale)
    qe=m.div(Q)+escape*T*w+m.v*loss-p
    star=m.v*n*gas.rates(T)[1]
    sink=m.v*scale*(n*u*(2e-13+2.05e-13*np.exp(-4.95/T))+2*6.2e-16*u**2)
    se=gas.quench(m)*u*m.v+gas.dm*m.div(m.faces(u))+wall(m,gas.dm,np.sqrt(8*C.k*Tg/(pi*M))/4.)*u+sink-star
    el=n*3*me/M*(T-C.k*Tg/e)*gas.collision(T)
    excitation=gas.quench(m)*u*m.v+wall(m,gas.dm,np.sqrt(8*C.k*Tg/(pi*M))/4.)*u
    audit=abs(np.sum((15.76+escape*T)*w+11.55*excitation+el*m.v)/p.sum()-1.)
    return w,[norm(re)/norm(s),norm(qe)/norm(p),norm(se)/norm(star),abs(re.sum())/s.sum(),abs(qe.sum())/p.sum(),audit]
def reference(em,gas,d,I,*,tol=2e-7,relax=.76,history=6,limit=100,seed=1.):
    m=em.mesh
    z=m.particle(np.ones(m.shape),nominal(gas.p).D)
    n=z/(z*m.v).sum()*m.vol*(I/16.)**2*seed
    T=np.full_like(n,2.2)
    u=np.full_like(T,1.)
    hist=[];t0=perf_counter()
    for it in range(limit):
        P,jr,jp,Ir,pr,pin=em.field(n,T,gas,d,I)
        if hasattr(gas, "illuminate"): gas.illuminate(m,P)
        D,K,W=transport(m,T,gas)
        u,ws=solve_star(m,n,T,gas,u,max(1.e-10,tol*.025))
        c=face(m,D)*m.g
        F=c*(n.ravel()[m.i]-n.ravel()[m.j])
        TT=energy_step(m,gas,T,n,u,P,face(m,K*n)*m.g,W*n,F,tol*.03)
        src,loss,_=rates(gas,TT,n,u)
        A=graph(m,c,W)
        nn=lin(m,A,m.v*src,D,W.sum()/np.sum(D*m.v),n,tol*.02)
        if nn.min()<=0:break
        y=np.stack([np.log(nn),2*np.log(TT)])
        x=np.stack([np.log(n),2*np.log(T)])
        f=y-x;err=abs(f).max()
        if err<tol:
            wallflux,re=evaluate(m,gas,n,T,u,P)
            Pa=np.sum(P*m.v)
            return (n,T,P,jr,jp,u,wallflux),[it+1,perf_counter()-t0,err,*re,Pa,pr,pin,abs(Ir),n.max(),T.min(),T.max(),u.max()]
        hist.append((y,f))
        if len(hist)>history+1:hist.pop(0)
        if len(hist)>1:
            F=np.stack([(a[1]-f).ravel() for a in hist[:-1]])
            z=np.linalg.lstsq(F@F.T,-F@f.ravel(),rcond=1e-11)[0]
            y=y+sum(v*(u1[0]-y) for u1,v in zip(hist[:-1],z))
        x=x+np.clip(relax*(y-x),-1.2,1.2)
        n=np.exp(x[0]);T=np.exp(x[1]/2)
        if n.max()<1.e-6 or n.max()>1.e5:break
    raise ArithmeticError((I,d,gas.p,it,n.max(),T.min(),T.max()))
