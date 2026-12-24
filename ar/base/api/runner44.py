"""Finite correction solver. Radiation learned from 2D, 3D distribution assembled on F."""
from spectral44 import *
from design44 import *
from energy import Audit,critical
from rescale import scale_rec
from closure import infer
from spatial43 import recover
from scipy.fft import rfft,irfft
from multiprocessing import Pool
class Response:
    def __init__(self,m,law,beta):
        self.m=m
        L,self.V,self.U=m.diag(walllimit)
        self.A=law(L)
        self.den=centre[3]*L+self.A
        self.delta=(surface(m,centre)-centre[3]*(m.wallr/(.5*m.dr+walllimit/bvel)+m.wallz/(.5*m.dz+walllimit/bvel)))/m.v
        self.beta=beta
    def project(self,x):
        return self.U.T@rfft(x,axis=2).transpose(2,0,1)@self.V
    def back(self,x):
        return irfft((self.U@x@self.V.transpose(0,2,1)).transpose(1,2,0),n=self.m.nt,axis=2)
    def loss(self,x):
        m=self.m;n,T,u=x.reshape(3,*m.shape)
        S,a,b,l=factors(n,T,u,centre)
        y=(self.beta*S+a*u)*m.sv
        diag=l+a+b+self.delta
        # fixed-cost symmetric preconditioned Richardson for internal resonance group
        h=.5*(diag.max()+diag.min());k=1/(self.den+h);v=h-diag
        z=self.project(y)*k
        for _ in range(4):z=self.project(y+v*self.back(z))*k
        return (self.back(self.A*z)*m.sv).ravel()
def model(rec,kind):
    if kind in ('one','pair','cone','inner','fixed'):
        beta,law,err=stieltjes(rec[:1] if kind in ('one','fixed') else rec[[0,2]] if kind=='inner' else rec[:2],fixed=.5 if kind=='fixed' else None)
        if kind=='cone':
            beta,L,F,w=estimate(rec[:1]);law=lambda l:predict(l,L,F)
        t=list(centre);t[0]=beta;t[2]=float(law(op('ax').mesh.diag(walllimit)[0])[0,0,0]*.001)
        return t,law,err
    if kind=='local':return list(infer(rec[:1])),None,0
    if kind=='local2':
        t,w=recover(rec[:2]);return t,None,w.cost
    if kind=='nom':return list(centre),None,0
    raise ValueError(kind)
def prep(rec,kind,steps=12):
    from response38 import Balance
    t,law,err=model(rec,kind)
    tools=[]
    for i in (4.6,13.,7.5):
        a=t.copy()
        if kind=='local2':a[2]=a[2].ravel()
        b=Audit(scale_rec(rec[0],i/7.5),a,steps)
        if kind=='local2':
            b.t.t=t.copy();b.t.t[2]=np.broadcast_to(t[2],b.op.m.shape).ravel()
        if law is not None:
            fn=Response(b.op.m,law,t[0])
            def residual(x,a,q,fn=fn,base=b.t):
                R=Balance.fun(base,x,a,0.)
                R[2]+=fn.loss(x)
                return R
            b.t.fun=residual
        tools.append(b)
    return tools,t,err
def anchor44(j,I):
    return (2 if I<=8 else 1) if j>=6 else (0 if I<=7 else 2 if I<=11 else 1)
def solvepair(tools,t,j,I):
    b=tools[anchor44(j,I)];m=b.op.m
    P=[];out=[];fields=[]
    for d in families[j]:
        p,n=b.run(d,I)
        E,N=critical(m,t,*b.last_x,p)
        P.append(reduce(m,p));out.append([E,N,b.trace[-1],(m.v*p).sum()])
        fields.append([n,p])
    return np.array(P),np.array(out),np.array(fields)
if __name__=='__main__':
    import sys
    for a in range(6):
        rec=np.load(f'lab/rec{a}.npz')['X']
        for name in ['one','pair','inner','local2']:
            t,l,err=model(rec,name)
            print(a,name,round(t[0],6),np.min(t[2]),np.max(t[2]),err,flush=True)
    for a in [0,3]:
        rec=np.load(f'lab/rec{a}.npz')['X']
        for name in ['one','local']:
            s=process_time()
            v,t,err=prep(rec,name)
            print(a,name,'time',process_time()-s)
            for j in [0,4,7]:
                for I in [6.,10.,17.]:
                    s=process_time();p,b,_=solvepair(v,t,j,I); print(j,I,round(process_time()-s,3),b[:,0].max(),b[:,2].max(),b[:,3],flush=True)
