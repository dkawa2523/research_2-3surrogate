"""Cost reduction: one internal update per correction, start afresh at each driven state."""
import inspect
from fly44 import *
class Reuse(Reduced):
    def loss(self,x):
        m=self.m;n,T,u=x.reshape(3,*m.shape)
        S,a,b,l=factors(n,T,u,centre)
        y=(self.beta*S+a*u)*m.sv
        diag=l+a+b+self.dw
        shift=.5*(diag.max()+diag.min())
        V=shift-diag
        inv=1./(self.eig+shift).reshape(len(self.M),m.nz,m.nr).transpose(1,2,0)
        z0=self.last if self.last is not None else 0.
        h=rfft(y+V*z0,axis=2)
        z=irfft(self.mat(self.R,inv*self.mat(self.RT,h)),n=m.nt,axis=2)
        self.last=z
        return (irfft(self.mat(self.A,rfft(z,axis=2)),n=m.nt,axis=2)*m.sv).ravel()
def build(rec,beta,law,err,q=0.,steps=9,w=5):
    m=op('ax').mesh;L=m.diag(walllimit)[0]
    t=list(centre);t[0]=beta;t[2]=law(L)[0,0,0]*.001
    tools=[];fn=None
    for i in (4.6,13.,7.5):
        tool=Audit(scale_rec(rec[0],i/7.5),t,steps)
        if fn is None:
            fn=Reuse(tool.op.m,law,beta,w=w)
            if np.ndim(q):
                fn.A+=np.diag(q.ravel())[None]
                fn.dw=fn.dw+q
        def residual(x,a,q,base=tool.t,owner=tool):
            if not owner.trace:fn.last=None
            r=Balance.fun(base,x,a,0.);r[2]+=fn.loss(x);return r
        tool.t.fun=residual
        tools.append(tool)
    return tools,t,err
def joint(rec,name):
    beta,law,err=fitflight(rec[:1] if name=='free' else rec[:2],name)
    return build(rec,beta,law,err)
def light(job):
    ns={}
    s=inspect.getsource(run).replace("['pair','local2']","['pair','local2','recip','double']").replace("'forecast/","'reuse/")
    exec(s,dict(globals(),prep=joint),ns)
    ns['run'](job)
if __name__=='__main__':
    with Pool(2) as p:p.map(light,product(range(2),['free','recip'],['fly'],[8]))
