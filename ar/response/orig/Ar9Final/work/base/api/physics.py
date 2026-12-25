"""Two 4s groups, common collision energetics and neutral diffusion. n,u normalized to 1e17 m^-3."""
from medium import *
from fastem38 import FastEM
from time import process_time
import pandas as pd
from pathlib import Path
from scipy.sparse.linalg import spsolve
Pgas=3.
gas=Argon(Pgas,0,0)
vth=np.sqrt(8*C.k*Tg/(pi*M))
base=Loops(dx=0,ar=0)
inner=Loops((.023,.041,.060),0,.022,0)
outer=Loops((.090,.111,.131),0,.022,0)
shots=[(base,4.6),(base,13.),(base,7.5),(base,17.),(inner,7.5),(outer,7.5)]
# beta, k_mr (1e-13 m3/s), Aeff (1e3/s), neutral D, surface probability.
lo=np.array([.30,1.60,28.,.20,.74])
hi=np.array([.70,2.20,89.,.29,.88])
centre=(hi+lo)/2
half=(hi-lo)/2
def params(h):return centre+half*np.array(h)
def surface(m,t):
    _,_,_,D,g=t
    return wall(m,D,vth*g/(2*(2-g)))
def factors(n,T,u,t):
    B,k,A,D,g=t
    S=n*gas.rates(T)[1]
    a=k*1e-13*scale*n
    b=a*(5./3.)*np.exp(.07524/T)
    l=scale*(n*(2.e-13+2.05e-13*np.exp(-4.95/T))+2*6.2e-16*u)
    return S,a,b,l
@lru_cache(9)
def op(name):
    nr,nz,nt,nk,mm={'ax':(18,12,1,9,0),'ax2':(27,18,1,13,0),'ax3':(36,24,1,18,0),'C':(10,6,16,4,3),'M':(14,9,24,5,4),'F':(18,12,32,6,5),'X':(22,15,40,7,6),'Y':(26,18,48,8,7)}[name]
    return (Vacuum if nt==1 else FastEM)(Mesh(nr,nz,nt),nk,mm)
def groups(m,t,n,T,h,r,tol):
    B,k,A,D,g=t
    U=h+r
    S,a,b,l=factors(n,T,U,t)
    V=m.v; W=surface(m,t)
    def step(C,Y,z):
        L=graph(m,D*m.g,W+V*C)
        if m.nt==1:return spsolve(L,(Y*V).ravel()).reshape(m.shape)
        return lin(m,L,Y*V,D,(W.sum()/m.vol+C.mean())/D,z,tol)
    M1=step(l+a,(1-B)*S+b*r,h)
    R1=step(l+b+A*1000,B*S+a*M1,r)
    return M1,R1
def check(m,t,n,T,P,h,r):
    u=h+r
    B,k,A,dm,g=t
    S,a,b,l=factors(n,T,u,t)
    V=m.v;W=surface(m,t)
    H=lambda x:dm*m.div(m.faces(x))+(W+V*l)*x
    rh=H(h)+V*(a*h-b*r-(1-B)*S)
    rr=H(r)+V*((1000*A+b)*r-a*h-B*S)
    D,K,we=transport(m,T,gas)
    F=face(m,D)*m.faces(n)
    Q=face(m,K*n)*m.faces(T)+2.5*face(m,T)*F
    src,loss,_=rates(gas,T,n,u)
    re=m.div(F)+we*n-V*src
    p=P*V/(e*scale)
    qe=m.div(Q)+escape*T*we*n+V*loss-p
    el=n*3*me/M*(T-C.k*Tg/e)*gas.collision(T)
    close=((15.76+escape*T)*we*n+V*el+11.55*(W*u+V*(1000*A*r))).sum()
    return np.array([norm(re)/norm(V*src),norm(qe)/norm(p),norm(rh)/norm(V*S),norm(rr)/norm(V*S),abs(close/p.sum()-1)])
def compute(t,d,I,name='ax',tol=None,relax=.79):
    em=op(name);m=em.mesh
    em.last=None
    if tol is None:tol=2e-9 if m.nt==1 else 3e-7
    z=m.particle(np.ones(m.shape),nominal(Pgas).D)
    n=z/(z*m.v).sum()*m.vol*(I/16.)**2
    T=np.full_like(n,2.2)
    h=np.ones_like(n);r=h.copy();hist=[]
    for it in range(110):
        P,jr,jp,Ir,pr,pin=em.field(n,T,gas,d,I)
        D,K,W=transport(m,T,gas)
        hh,rr=groups(m,t,n,T,h,r,tol*.02)
        u=hh+rr
        c=face(m,D)*m.g
        F=c*(n.ravel()[m.i]-n.ravel()[m.j])
        TT=energy_step(m,gas,T,n,u,P,face(m,K*n)*m.g,W*n,F,tol*.03)
        src,loss,_=rates(gas,TT,n,u)
        nn=lin(m,graph(m,c,W),m.v*src,D,W.sum()/np.sum(D*m.v),n,tol*.02)
        if min(nn.min(),hh.min(),rr.min())<=0:break
        y=np.log(np.stack((nn,TT*TT,hh,rr)))
        x=np.log(np.stack((n,T*T,h,r)))
        f=y-x
        if abs(f).max()<tol:
            diag=check(m,t,n,T,P,h,r);power=(m.v*P).sum()
            if power<.25:break
            return np.stack((n,T,P,h+r)),np.r_[it+1,diag,power,abs(power+pr-pin)/power,T.min(),T.max(),n.max()]
        hist.append((y,f));hist=hist[-7:]
        if len(hist)>1:
            F=np.stack([(fv-f).ravel() for _,fv in hist[:-1]])
            coeff=np.linalg.lstsq(F@F.T,-F@f.ravel(),rcond=1e-11)[0]
            y=y+sum(v*(u1-y) for v,(u1,_) in zip(coeff,hist[:-1]))
        z=x+np.clip(relax*(y-x),-1.2,1.2)
        n,T,h,r=np.exp(z);T=np.sqrt(T)
        if n.max()<1.e-6 or n.max()>1.e5:break
    raise ArithmeticError((name,t,d,I,it,n.max(),T.min(),T.max()))
def rel(m,X,Y):
    return np.sqrt(np.sum(m.v*(X-Y)**2,axis=(-1,-2,-3))/np.sum(m.v*((X+Y)/2)**2,axis=(-1,-2,-3)))
if __name__=='__main__':
 for j,(d,I) in enumerate(shots):
    t=process_time();a,b=compute(centre,d,I);print(j,process_time()-t,b)
