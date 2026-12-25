"""Argon quasineutral bulk. SI except eV and number density in 1e17 m^-3."""
import numpy as np
from scipy import constants as C
from numpy.linalg import norm
from scipy import sparse
from scipy.linalg import eigh
from scipy.fft import rfft,irfft
from functools import lru_cache
from dataclasses import dataclass,replace
from time import perf_counter
from math import pi
R=.15; H=.10; f=13.56e6; omega=2*pi*f
e=C.e;me=C.m_e;M=39.948*C.u;mu=C.mu_0;scale=1e17
Tg=330.;T0=2.5;bvel=np.sqrt(e*T0/M);escape=7.
@dataclass(frozen=True)
class Gas:
    p:float
    D:float
    chi:float
    cm:float
    ci:float
    cx:float
    @property
    def Ng(self):return self.p/(C.k*Tg)
    def collision(self,T):return self.cm*self.Ng*3.9e-13*np.exp(-4.6/T)
    def rates(self,T):
        a=self.Ng*self.ci*2.34e-14*T**.59*np.exp(-17.44/T)
        b=self.Ng*self.cx*2.48e-14*T**.33*np.exp(-12.78/T)
        return a,b
    def energy(self,T):
        i,x=self.rates(T)
        el=3*me/M*(T-C.k*Tg/e)*self.collision(T)
        q=i*15.76+x*12.14+el
        dq=(15.76*i*(.59+17.44/T)+12.14*x*(.33+12.78/T))/T+el*4.6/T**2+3*me/M*self.collision(T)
        return i,q,dq
def nominal(p):
    Ng=p/(C.k*Tg)
    nu=Ng*3.9e-13*np.exp(-4.6/T0)
    return Gas(p,1.6e-4*2.687e25/Ng*(T0+C.k*Tg/e),2.5*e*T0/(me*nu),1.,1.,1.)
def eigen(A):return np.linalg.eigh(A)
class Mesh:
    def __init__(self,nr,nz,nt):
        self.shape=nz,nr,nt
        self.nr=nr;self.nz=nz;self.nt=nt
        self.dr=dr=R/nr;self.dz=dz=H/nz;dt=2*pi/nt
        self.r=r=(np.arange(nr)+.5)*dr;self.z=(np.arange(nz)+.5)*dz # depth from window
        self.t=(np.arange(nt)+.5)*dt
        self.v=v=np.broadcast_to((r*dr*dz*dt)[None,:,None],self.shape).copy()
        self.vol=v.sum();self.sv=np.sqrt(v)
        self.area=v[0]/dz
        self.wallr=np.zeros(self.shape);self.wallz=np.zeros(self.shape)
        self.wallr[:,-1,:]=R*dt*dz
        self.wallz[[0,-1]]=self.area
        # Conductances A_face / center distance.
        self.edges=[];ind=np.arange(v.size).reshape(v.shape)
        for ax in range(3 if nt>1 else 2):
            i=ind if ax==2 else np.take(ind,np.arange(ind.shape[ax]-1),axis=ax)
            j=np.roll(ind,-1,axis=ax) if ax==2 else np.take(ind,np.arange(1,ind.shape[ax]),axis=ax)
            if ax==0:g=v[:-1]/dz**2
            if ax==1:g=(v[:,:-1]+v[:,1:])*.5/dr**2
            if ax==2:g=v/(dt*r[None,:,None])**2
            self.edges.append((i.ravel(),j.ravel(),g.ravel()))
        self.i,self.j,self.g=[np.concatenate(a) for a in zip(*self.edges)]
        self.neu=self.diag(0.)
    def faces(self,n):return (n.ravel()[self.i]-n.ravel()[self.j])*self.g
    def div(self,q):
        return (np.bincount(self.i,q,minlength=self.v.size)-np.bincount(self.j,q,minlength=self.v.size)).reshape(self.shape)
    def wall(self,D):
        return self.wallr/(1/bvel+.5*self.dr/D)+self.wallz/(1/bvel+.5*self.dz/D)
    @lru_cache(60)
    def diag(self,D):
        h=self.dz;r=self.r;nr=self.nr
        Z=np.diff(np.eye(self.nz),axis=0)/h;Z=Z.T@Z
        F=np.diff(np.eye(nr),axis=0)/self.dr
        A=F.T@np.diag(.5*(r[1:]+r[:-1]))@F/np.sqrt(r[None,:]*r[:,None])
        if D:
            A[-1,-1]+=R/r[-1]/(self.dr*(D/bvel+.5*self.dr))
            Z[0,0]+=1/(h*(D/bvel+.5*h));Z[-1,-1]+=1/(h*(D/bvel+.5*h))
        m=2*np.sin(np.arange(self.nt//2+1)*pi/self.nt)/(2*pi/self.nt)
        la,Us=eigen(A+np.array([np.diag((mm/r)**2) for mm in m]))
        lz,U=eigen(Z)
        return np.maximum(la[:,None,:]+lz[None,:,None],0),Us,U
    def inverse(self,b,D=0,shift=0):
        lam,V,U=self.diag(D)
        b=(b/self.sv)
        F=rfft(b,axis=2).transpose(2,0,1) if self.nt>1 else b.transpose(2,0,1)
        w=U@((U.T@F@V)/(lam+shift))@V.transpose(0,2,1)
        w=w.transpose(1,2,0)
        return (irfft(w,n=self.nt,axis=2) if self.nt>1 else w)/self.sv
    def particle(self,s,D):return self.inverse(self.v*s/D,D)
    def terms(self,n,T,law):
        # centered enthalpy and arithmetic face density for heat conduction
        i,j,g=self.i,self.j,self.g;N=n.ravel();u=T.ravel()
        F=law.D*g*(N[i]-N[j])
        conv=self.div(1.25*(u[i]+u[j])*F)
        conduct=self.div(.5*g*(N[i]+N[j])*(u[i]-u[j]))
        return conv,conduct
    def residual(self,n,T,P,law):
        I,Q,dQ=law.energy(T)
        conv,cond=self.terms(n,T,law);L=self.wall(law.D)*n
        part=law.D*self.div(self.faces(n))+L-n*I*self.v
        power=P*self.v/(e*scale)
        en=conv+law.chi*cond+escape*T*L+self.v*n*Q-power
        return [norm(part)/norm(n*I*self.v),norm(en)/norm(power),abs(part.sum())/(n*I*self.v).sum(),abs(en.sum())/power.sum()]
    def temperature(self,n,T,P,law,tol):
        # Newton, solve conditioned linear heat equation by PCG, lag the small convective flux.
        i,j=self.i,self.j;N=n.ravel()
        k=.5*(N[i]+N[j])*self.g
        f=1.25*law.D*self.g*(N[i]-N[j])
        w=escape*self.wall(law.D)*n
        power=P*self.v/(e*scale)
        c=law.chi
        sqrt=np.sqrt(n)
        def cond(v):return self.div(k*(v.ravel()[i]-v.ravel()[j]))
        for step in range(15):
            I,Q,dQ=law.energy(T)
            z=T.ravel()
            r=(power-self.v*n*Q-self.div(f*(z[i]+z[j]))-T*w)/c-cond(T)
            diag=(w+self.v*n*dQ)/c
            rn=norm(r)
            if rn<tol*norm(power)/c:break
            shift=diag.sum()/np.sum(self.v*n)
            dt=np.zeros_like(T)
            for it in range(75):
                y=self.inverse(r/sqrt,0,shift)/sqrt
                h=np.vdot(r,y)
                v=y if it==0 else y+(h/prev)*v
                Av=cond(v)+diag*v
                a=h/np.vdot(v,Av)
                dt+=a*v
                r-=a*Av
                prev=h
                if norm(r)<.008*rn:break
            T=T+np.clip(dt,-.32*T,.4*T)
        return T
