"""Prospective change of line shape and geometry. Source of the first common record is lab/fly1."""
from reuse44 import *
from transport import flight,reciprocal
import transport44 as rt
import runner44
import truth44
from scipy.interpolate import RegularGridInterpolator
from functools import lru_cache
from types import FunctionType
custom=[make((26,41,56),19,30,42,81,14,(12,155)),make((30,44,58),17,30,43,81,15,(17,154))]
Bpair=(.45,.50)
def qof(x,b):
    m=op('ax').mesh
    Y,c,d=reciprocal.parts(x,m).reshape(3,*m.shape)/m.sv
    r=c+b*d
    assert r.min()>0 and np.all(r<x[3])
    return (Y-flight.operator(m,1,3).net(r))/r
@lru_cache(None)
def make(b,g):
    m=op(g).mesh
    q=np.load('confirm/rec%.2f.npz'%b)['q']
    if g not in ('F','ax'):
        a=op('ax').mesh
        f=RegularGridInterpolator((a.z,a.r),q[:,:,0],bounds_error=False,fill_value=None)
        q=f((np.clip(m.z[:,None],a.z.min(),a.z.max()),np.clip(m.r[None,:],a.r.min(),a.r.max())))[...,None]
    class Op:
        def net(self,r):return flight.operator(m,1).net(r)+q*r
        def solve(self,C,src,prev,tol):return flight.operator(m,1).solve(C+q,src,prev,tol)
    local=dict(vars(rt),operator=lambda m,i:Op())
    funcs={f.__name__:FunctionType(f.__code__,local,f.__name__,f.__defaults__) for f in (rt.groups,rt.check)}
    import physics as p
    return FunctionType(p.compute.__code__,dict(vars(p),**funcs),'run',p.compute.__defaults__)
def solve(b,d,I,g):
    return make(b,g)((0,b),d,I,g)
def recs():
    raw=np.load('lab/fly1.npz');x=raw['X'][0]
    for b in Bpair:
        q=qof(x,b) if b!=.5 else np.zeros_like(x[0])
        assert q.min()>=0
        np.savez('confirm/rec%.2f.npz'%b,q=q)
        a,z=solve(b,base,7.5,'ax')
        t=process_time();r,stats=solve(b,base,13.,'ax');c=process_time()-t
        R=np.stack([x,r]);e=rel(op('ax').mesh,x,a)
        print('axis',b,q.min(),q.max(),e,reciprocal.beta(R))
        np.savez('confirm/rec%.2f.npz'%b,q=q,X=R,cpu=[raw['cpu'][0],c],e=e)
def pred(which):
    runner44.families=custom
    raw=np.load('confirm/rec%.2f.npz'%(Bpair[which] if which<2 else Bpair[0]))
    R=raw['X'];t0=process_time()
    b=reciprocal.beta(R)[0] if which<2 else .475
    q=qof(R[0],b)
    if q.min() < -1:raise ArithmeticError(q.min())
    q=q.clip(min=0)
    tools,t,_=implicit(R,b,lambda l:rt.symbol(l,1),0.,q,steps=12,w=3)
    v=[];E=[];L=[];ts=[]
    for j in range(len(custom)):
        out=[]
        for I in [6.,10.,17.]:
            y,z,f=solvepair(tools,t,j,I);out.append(y);E.append(z)
        v.append(np.stack(out,axis=1))
    V=np.array(v);D=contrast(V);B=roots44(V)
    chosen=prioritized(V,B)
    cost=process_time()-t0+raw['cpu'][:(2 if which<2 else 1)].sum()
    for j in range(len(custom)):
        t0=process_time();y,z,f=solvepair(tools,t,j,8.)
        L.append(roots44(np.concatenate([V[j,:,:1],y[:,None,:],V[j,:,1:]],axis=1)[None])[:,0])
        ts.append(process_time()-t0)
    np.savez('confirm/p%d.npz'%which,B=B,B4=np.stack(L,axis=1),D=D,E=E,cost=cost,tc4=ts,j=chosen,V=V)
    print('pred',which,b,cost,ts,chosen,np.array(E)[...,0].max(),label(D),B[1])
def proxy(job):
    src,a,g,j,k,I,save=job
    tic=process_time()
    try:
        y,z=solve(Bpair[a],custom[j][k],I,g)
        v=reduce(op(g).mesh,y[2])
    except (ArithmeticError,ValueError,RuntimeError):
        print('failure',job,flush=True)
        v=np.full(9,np.nan);z=np.full(11,np.nan)
    return v,None,[src,a,g,j,k,I,process_time()-tic,*z]

def implicit(rec,beta,law,err,q,steps,w):
    t=list(centre);t[0]=beta;t[2]=law(op('ax').mesh.diag(walllimit)[0])[0,0,0]*.001
    tools=[];fn=None
    for i in (4.6,13.,7.5):
        tool=Audit(scale_rec(rec[0],i/7.5),t,steps)
        if fn is None:
            fn=Reuse(tool.op.m,law,beta,w=w)
            fn.A+=np.diag(q.ravel())[None]
            fn.M+=np.diag(q.ravel())[None]
            fn.eig,fn.R=np.linalg.eigh(fn.M);fn.RT=fn.R.transpose(0,2,1).copy()
        def residual(x,a,q,base=tool.t,owner=tool):
            if not owner.trace:fn.last=None
            r=Balance.fun(base,x,a,0.);r[2]+=fn.loss(x);return r
        tool.t.fun=residual
        tools.append(tool)
    return tools,t,err
def ref():
    ns={}
    s=inspect.getsource(truth44.run).replace("na=2 if src=='fly' else 6",'na=2').replace('range(8),currents','range(2),currents').replace('na,8,3','na,2,3').replace("if g=='X':np.save","if False:np.save").replace('r-l>.08','r-l>.01').replace('step in range(8)','step in range(10)')
    exec(s,dict(vars(truth44),sample=proxy),ns)
    with Pool(6) as pl:ns['run']('confirm',pl)
if __name__=='__main__':
    if 'pred' in sys.argv:
        recs()
        with Pool(3) as p:p.map(pred,range(3))
    if 'ref' in sys.argv:ref()
