"""Fixed-power step at a specified plasma power, quasi-static RF, non-local transfer."""
from anchor45 import *
from confirm44 import implicit,critical,reduce,scale_rec
import transport44 as rt
from closure import Balance
from reuse44 import Reuse
from energy import Audit
def law(l,i,mode):
    lib,b,r=record(l,i)
    hi=r['X'][0];c=r['cpu'][0]
    if mode in ('near','low','loonly','far'):
        u=np.load(f'ax/{l}{i}.npz');k=1 if mode=='far' else 0
        rec=u['R'][k]
        if mode in ('loonly','low'):c=0.
        c+=u['C'][k]
    else:rec=hi
    tic=process_time()
    if mode in ('near','far'):
        beta=reciprocal.beta([hi,rec])[0]
    elif mode=='pair':
        beta=reciprocal.beta(r['X'])[0];c+=r['cpu'][1]
    else:beta=np.mean(lib.Bpair)
    if mode in ('loonly','low'):
        q=lib.qof(rec,beta)
    else:q=lib.qof(hi,beta)
    return beta,q,rec,c+process_time()-tic
def tool(l,beta,q,rec,s=1.,w=3):
    a=list(centre);a[0]=beta
    a[2]=rt.symbol(op('ax').mesh.diag(1.e-12)[0][0,0,0:1],l)[0]*.001
    x=rec.copy()
    x[[0,2]]*=s
    h=Audit(x,a,10)
    fn=Reuse(h.op.m,lambda y:rt.symbol(y,l),beta,w=w)
    fn.A+=np.diag(q.ravel())[None];fn.M+=np.diag(q.ravel())[None]
    fn.eig,fn.R=np.linalg.eigh(fn.M);fn.RT=fn.R.transpose(0,2,1).copy()
    return h,fn
def solve(p,d,W,num=10,history=False):
    h,fn=p
    m=h.op.m;t=h.t;o=h.op
    s,J,sc=o.load(o.setup(d),1.,target=W)
    # Obtain the initial required current exactly for this frozen axisymmetric conductivity.
    z=o.rho/s
    Punit=.5*z.real*(abs(J)**2).sum(0)
    ext=o.setup(d)
    h0,g,M0,a=ext
    damp=-1j*omega*s/(1+s*o.poles)
    Ir=a*(M0+(g*h0*damp).sum())/(1-a*(g*g*damp).sum())
    v=damp*(h0+Ir*g)
    p0=.5*(1j*omega*((v*h0).sum()+M0*Ir)).real-.5*(0 if a==0 else (-1j*omega/a).real)*abs(Ir)**2
    I0=np.sqrt(W/p0)
    x=h.x0.copy();x[0]*=s
    B1=J;hist=[];fn.last=None;trace=[];vals=[]
    for it in range(num+1):
        n,T,u=x
        z1=me*(o.g.collision(T)+1j*omega)/(e**2*scale*n)
        r=(z-z1)/(z+z1)
        B2=J+2*sc(z*r*B1)-r*B1
        P=.5*z1.real*(abs((1+r)*B2)**2).sum(0)
        factor=W/(P*m.v).sum()
        I=I0*np.sqrt(factor);P*=factor
        if history:vals.append(np.r_[I,*critical(m,None,n,T,u,P),reduce(m,P)])
        if it==num:break
        R=Balance.fun(t,x.reshape(3,-1),t.a,0.)
        R[2]+=fn.loss(x);R[1]-=(P*m.v/(e*scale)).ravel()
        step=-h.solve(R.reshape(x.shape))
        f=(step/h.x0).ravel()
        trace.append(np.sqrt(f@f/f.size));znext=x+step
        if hist:
            F=np.stack([h0[0]-f for h0 in hist])
            coeff=np.linalg.lstsq(F@F.T,-F@f,rcond=1.e-10)[0]
            xn=znext+sum(w*(v-znext) for w,(_,v,_) in zip(coeff,hist))
            Bn=B2+sum(w*(v-B2) for w,(_,_,v) in zip(coeff,hist))
        else:xn,Bn=znext,B2
        hist.append((f,znext,B2))
        if len(hist)>4:hist.pop(0)
        x=np.clip(xn,.35*x,2.5*x);B1=Bn
    if history:return np.array(vals)
    return np.r_[I,I0,*critical(m,None,n,T,u,P),trace[-1],reduce(m,P)],np.stack([n,P])
if __name__=='__main__':
    for mode in ['near','loonly','far','mid']:
        b,q,a,c=law(1,0,mode);print(mode,b,q.min(),q.max(),c)
        st=process_time()
        h=tool(1,b,q.clip(min=0),a)
        print('prep',process_time()-st)
        for w in [.035,.25,.72,1.6,4.]:
            st=process_time()
            z=solve(h,B.custom[0][0],w,16,True)
            print(w,round(process_time()-st,3),np.round(z[[0,3,6,9,12,16],0],5),np.round(z[[6,12,16],1],5))
