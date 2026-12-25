"""Learn from the 2D balances. No wall_id, lifetime_id, or 3D reference input."""
from transfer import Modal,global_model,Mesh,solver
from bulk import e,scale,me,M,C,Tg,T0,R,H,nominal,pi,omega,escape
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.fft import rfft,irfft
from scipy.special import jv
from time import process_time

class Law:
    def __init__(self,p):
        self.base=nominal(p)
        self.p=p
        self.dm=1.6/p
    def collision(self,T):
        z=np.log(T)
        return self.base.Ng*2.336e-14*T**1.609*np.exp(.0618*z*z-.1171*z**3)
    def dk(self,T):
        b=C.k*Tg/e
        return self.base.D*(T+b)/(T0+b),2.5*e*T/(me*self.collision(T))

class Balance:
    """Integrated FV laws on a meridional slice. Local unknowns are x=(n,T,v)."""
    def __init__(self,p,m,rec,known=False):
        self.m=m;self.g=g=Law(p)
        self.x=x=rec[[0,1,3]].reshape(3,-1)
        n,T,v=x;N=n.size;self.N=N
        self.V=m.v.ravel();self.r=np.tile(m.r,m.nz)
        i,j=m.i,m.j
        self.G=sparse.csr_matrix((np.r_[np.ones(len(i)),-np.ones(len(i))],
                      (np.r_[i,j],np.tile(np.arange(len(i)),2))),shape=(N,len(i)))
        self.ws=self.wall(g.dm,np.sqrt(8*C.k*Tg/(pi*M))/4)
        # Unknown loss coefficient at each boundary cell, shared by the faces at a corner.
        D,_=g.dk(T)
        z=self.fun(x,np.zeros(N),np.zeros(N))
        target=-z[0]/n
        self.q=-z[2]/(v*self.V)
        mask=m.wallr.ravel()+m.wallz.ravel()>0
        lo=np.zeros(N);hi=np.full(N,10.)
        for _ in range(38):
            a=.5*(lo+hi)
            below=self.wall(D,a*np.sqrt(e*T/M))<target
            lo=np.where(below,a,lo);hi=np.where(below,hi,a)
        self.a=np.where(mask,.5*(lo+hi),0.)
        self.mask=mask
        if known: self.a[:]=.5;self.q[:]=45500.
        assert self.q.min()>0 and self.a[mask].min()>0
    def wall(self,D,speed):
        m=self.m
        return m.wallr.ravel()*speed/(1+.5*m.dr*speed/D)+m.wallz.ravel()*speed/(1+.5*m.dz*speed/D)
    def fun(self,x,a,q):
        n,T,v=x;g=self.g;m=self.m
        i,j=m.i,m.j;V=self.V
        avg=lambda x:.5*(x[i]+x[j])
        diff=lambda x:m.g*(x[i]-x[j])
        D,k=g.dk(T)
        F=avg(D)*diff(n)
        w=n*self.wall(D,a*np.sqrt(e*T/M))
        iz,ex=g.base.rates(T)
        step=scale*n*v*2.05e-13*np.exp(-4.95/T)
        ret=scale*n*v*2.e-13
        pool=scale*6.2e-16*v**2
        ela=n*3*me/M*(T-C.k*Tg/e)*g.collision(T)
        return np.stack([self.G@F+w-V*(n*iz+step+pool),
           self.G@(avg(n*k)*diff(T)+2.5*avg(T)*F)+escape*T*w+V*(15.76*n*iz+11.55*(n*ex-ret)+4.21*step-7.34*pool+ela),
           self.G@(g.dm*diff(v))+self.ws*v+V*(q*v+ret+step+2*pool-n*ex)])
    def jac(self):
        # Five-colour complex-step differentiation, no subtraction of near-equal numbers.
        m=self.m;N=self.N;idx=np.arange(N)
        row,col=np.r_[idx,m.i,m.j],np.r_[idx,m.j,m.i]
        color=(idx%m.nr+2*(idx//m.nr))%5
        parts=[]
        for ib in range(3):
            vals=[]
            for c in range(5):
                y=self.x.astype(complex)
                y[ib,color==c]+=1.e-24j
                vals.append(self.fun(y,self.a,self.q).imag/1.e-24)
            data=np.stack(vals,axis=2)[:,row,color[col]]
            parts.append([sparse.csc_matrix((v,(row,col)),shape=(N,N)) for v in data])
        return sparse.bmat(list(zip(*parts)),format='csc')
    def harmonic(self,ell):
        n,T,v=self.x
        D,k=self.g.dk(T)
        z=self.V*(ell/self.r)**2
        return sparse.bmat([[sparse.diags(D*z),None,None],
            [sparse.diags(2.5*T*D*z),sparse.diags(k*n*z),None],
            [None,None,sparse.diags(self.g.dm*z)]],format='csc')
    def maps(self,mm,freeze=False):
        J=self.jac();N=self.N
        self.factors=[]
        sz=2*N if freeze else 3*N
        for l in mm:
            self.factors.append(splu((J+self.harmonic(l))[:sz,:sz]))
        return self
    def apply(self,delta):
        y=rfft(delta,axis=-1).reshape(self.N,-1)*self.V[:,None]/(e*scale)
        z=np.zeros((2,self.N,len(self.factors)),complex)
        b=np.zeros((self.factors[0].shape[0],2))
        for j,L in enumerate(self.factors):
            b[self.N:2*self.N]=y[:,j].view(float).reshape(self.N,2) if y[:,j].flags.c_contiguous else np.column_stack((y[:,j].real,y[:,j].imag))
            r=L.solve(b)[:2*self.N]
            z[:,:,j]=(r[:,0]+1j*r[:,1]).reshape(2,-1)
        return irfft(z.reshape(2,*delta.shape[:2],-1),n=delta.shape[-1],axis=-1)

def means(x):
    w=2*np.arange(x.shape[-2])+1.
    return np.average(x[...,0].mean(-2),axis=-1,weights=w)[:,None,None,None]

class Predict:
    def __init__(self,p,rec,cheap,method):
        x=rec.astype(float); y=cheap.astype(float)
        z=y*means(x[:3])/means(y)
        self.kind=method
        self.detail=method in ('tangent','frozen','response','twice','damped')
        if method=='mean':base=z
        elif method=='density':
            base=z.copy();base[0]=x[0]
        elif method=='simple':base=y
        else:base=x[:3]
        self.op=o=Modal(int(p==6),record=base,skip=self.detail,known=Law(p))
        if self.detail:
            m=o.m
            mm=2*np.sin(np.pi*np.arange(m.nt//2+1)/m.nt)*m.nt/(2*np.pi)
            self.b=Balance(p,Mesh(m.nr,m.nz,1),x).maps(mm,method=='frozen')
            yn,yt=self.b.apply(np.broadcast_to(o.P,m.shape))
            self.cn=yn-o.n;self.ct=yt
            self.eta=np.sum(yn*m.v)/np.sum(o.n*m.v) if method!="frozen" else 1.
    def run(self,d,I):
        o=self.op
        if not self.detail:return o.predict(d,I)
        try:s,J,sc=o.load(o.setup(d),I,eta=self.eta)
        except ValueError:s,J,sc=o.load(o.setup(d),I)
        z=o.rho/s
        def calc(P):
            # Taylor expansion at fixed normalized power and log total power.
            a=np.sum(P*o.m.v)/o.W
            v,t=self.b.apply(P/a-o.P)
            x=v/o.n
            # Positive C1 continuation of 1+x for a large fractional depletion.
            shape=np.where(x>=-.5,1+x,.5*np.exp(2*x+1))
            return a*o.n*shape*np.exp(np.log(a)*self.cn/o.n),o.T+t+np.log(a)*self.ct
        P=.5*z.real*(abs(J)**2).sum(0);B=J
        for k in range(2 if self.kind in ('twice','damped') else 1):
            n,T=calc(P)
            if np.min(n)<=0 or np.min(T)<=0:raise ArithmeticError(('tangent invalid',s,n.min(),T.min()))
            z1=me*(o.g.collision(T)+1j*omega)/(e**2*scale*n)
            r=(z-z1)/(z+z1)
            B=J+2*sc(z*r*B)-r*B
            P1=.5*z1.real*(abs((1+r)*B)**2).sum(0)
            P=(P1+P)*.5 if self.kind=='damped' and k else P1
        n,_=calc(P)
        if n.min()<=0:raise ArithmeticError(('negative density',s,n.min()))
        return np.stack([P,n])
