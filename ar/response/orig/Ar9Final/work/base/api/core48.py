"""Power continuation from two axisymmetric records, no converged 3D states."""
from cross47 import *
import drive45 as pw
import inspect
from reuse44 import Reuse
from closure import Balance
from types import SimpleNamespace
import time
from math import sqrt
src=inspect.getsource(pw.solve).replace('s,J,sc=o.load(o.setup(d),1.,target=W)','ext=o.setup(d);s,J,sc=o.load(ext,1.,target=W)').replace('    ext=o.setup(d)\n','').replace('    return np.r_[I,I0,*critical(m,None,n,T,u,P),trace[-1],reduce(m,P)],np.stack([n,P])','    return I,I0,trace[-1],x,P')
exec(src,vars(pw),ns:={})
power=ns['solve']
def infer2(f,l,mode='pair'):
    x=f['a'];lib=[A,B][l];cost=f['ca'].item();t=process_time()
    if mode=='pair':
        h=f['h'];cost+=f['ch'].item()
        b=reciprocal.beta([h,x])[0];q=lib.qof(h,b)
    else:
        lo,hi=allowed(l,x)
        b=dict(mid=(lo+hi)/2,left=lo,right=hi)[mode]
        q=lib.qof(x,b)
    return b,q.clip(min=0),cost+process_time()-t
def low(f,l,g='C47',mode='pair'):
    b,q,c=infer2(f,l,mode);t=process_time()
    m=Mesh(*G[g][:2],1)
    v=remap(np.concatenate([f['a'],q[None]]),m)
    a=list(centre);a[0]=b;a[2]=rt.symbol(np.array([m.diag(1.e-12)[0][0,0,0]]),l)[0]*.001
    h=Lift(v[:4],a,10,g,m)
    fn=Reuse(h.op.m,lambda y:rt.symbol(y,l),b,w=3)
    fn.A+=np.diag(v[4].ravel())[None];fn.M+=np.diag(v[4].ravel())[None]
    fn.eig,fn.R=np.linalg.eigh(fn.M);fn.RT=fn.R.transpose(0,2,1).copy()
    return (h,fn),c+process_time()-t
def rfcorrect(x,em,d,W):
    n,T=liftstate(x) if x.shape[-1]!=40 else x[:2]
    assert min(n.min(),T.min())>0
    em.last=None
    P=em.field(n,T,gas,d,1.)[0]
    I=np.sqrt(W/(P*em.mesh.v).sum())
    return I,P*I**2
pre=make((21,36,51),20,30,39,76,14,(21,154))
if __name__=='__main__':
    f=dict(np.load('dev/record0.npz'))
    z=pd.read_csv('dev/extra.csv').query("g=='X' and p==0")
    for g in ['C47','X','F']:
        s,c=low(f,0,g);print('prep',g,c,flush=True)
        for w in [.4575,.72,1.07]:
            for n in [7,12,18]:
                t=process_time()
                i,i0,r,x,P=power(s,pre[0],w,n);t1=process_time()
                j=rfcorrect(x,op('X'),pre[0],w)[0] if g!='F' else 0
                print(w,n,np.round([i0,i,j,z.iloc[np.argmin(abs(z.W-w))].I,r,t1-t,process_time()-t1],6),flush=True)
