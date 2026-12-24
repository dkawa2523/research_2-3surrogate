"""Extra, unseen geometric and medium test of one nominal anchor, 10 A."""
from aux46 import *
from score43 import project
from functools import lru_cache
from types import FunctionType
import ref46
pars=[
 ((26,41,55),19,30,43,78,16,(12,158)),
 ((27,44,61),26,32,40,79,15,(22,162)),
 ((34,48,62,76),29,30,40,78,14,(20,161)),
 ((32,49,66),29,29,36,75,13,(53,157))]
fresh=[make(*s) for s in pars]
@lru_cache(None)
def solver2(k,g):
    m=op(g).mesh
    r=m.r[None,:,None]/R;z=m.z[:,None,None]/H
    l=k
    b=[.37,.61][k]
    q=[3500+96000*np.exp(-((r-.48)/.23)**2-z/.37),1700+66000*np.exp(-((z-.54)/.26)**2-(1-r)/.21)][k]
    class Op:
        def net(self,r):return flight.operator(m,l).net(r)+q*r
        def solve(self,C,src,prev,tol):return flight.operator(m,l).solve(C+q,src,prev,tol)
    ns=dict(vars(rt),operator=lambda m,i:Op())
    funcs={f.__name__:FunctionType(f.__code__,ns,f.__name__,f.__defaults__) for f in (rt.groups,rt.check)}
    def solve_f(d,I):
        run=space['compute'] if I==0 else physics.compute
        run=FunctionType(run.__code__,dict(vars(physics),**funcs),'run',run.__defaults__)
        return run((l,b),d,6.,g,target=.72) if I==0 else run((l,b),d,I,g)
    return solve_f
def acquire(k):
    tic=process_time()
    h=solver2(k,'ax')(base,7.5)[0];c=process_time()
    a=solver2(k,'ax')(base,0)[0];t=process_time()
    np.savez('fresh/record%d.npz'%k,h=h,a=a,ch=c-tic,ca=t-c)
def prepare(k,grid,steps,mode='near'):
    d=np.load('fresh/record%d.npz'%k);x=d['a'];cost=d['ca'];lib=[A,B][k]
    tick=process_time()
    if mode=='low':
        lo,hi=allowed(k,x)
        if hi<lo-1.e-6:raise ValueError((lo,hi))
        b=(hi+lo)/2;q=lib.qof(x,b).clip(min=0);u=synthetic(k,b,q)
    else:
        u=d['h'];cost=cost+d['ch'];b=reciprocal.beta([u,x])[0];q=lib.qof(u,b).clip(min=0)
    m=Mesh(*G[grid][:2],1);v=remap(np.concatenate([u,q[None]]),m)
    build=FunctionType(implicit.__code__,dict(implicit.__globals__,Audit=lambda *args:Lift(*args,grid,m)))
    tools=build([v[:4]],b,lambda y:rt.symbol(y,k),0.,v[4],steps=steps,w=3)[0]
    return tools,float(cost)+process_time()-tick,b
def compute_one():
    tic=process_time()
    a=compute(centre,base,7.5,'ax')[0];v=[]
    for g in ['F','X']:
        ma=Mesh(*G[g][:2],1)
        # only the 10 A evaluation uses a 7.5 A expansion center
        b=Lift(remap(a,ma),centre,12,g,ma)
        v.append(np.array([reduce(b.op.m,b.run(d,10.)[0]) for row in fresh for d in row]).reshape(4,2,1,9))
    shift=contrast(v[1])-contrast(v[0])
    np.savez('fresh/probe.npz',shift=shift,V=v,cost=process_time()-tic)
def predict_case(job):
    k,g,n,mode=job
    s,c,beta=prepare(k,g,n,mode)
    t=process_time()
    P=[];f=[];E=[]
    for row in fresh:
        for d in row:
            for ii in J:
                b=s[{0:0,1:2,2:2,4:1}[ii]];p,a=b.run(d,curr[ii])
                P.append(reduce(b.op.m,p));f.append(np.array([a,p],dtype='f4'))
                E.append(b.trace[-1])
    V=np.full((4,2,5,9),np.nan);V[:,:,J]=np.array(P).reshape(4,2,4,9)
    r=roots(V,J);z=contrast(V)[...,J];l=label(z)
    cost=c+process_time()-t
    probe=np.load('fresh/probe.npz');b=probe['shift'];t=process_time()
    y=z+b;L=V[:,:,J,-1].mean(1)
    adj=np.array([[rootone(curr[J],v,ll) for v in line] for ll,line in zip(L,y)]);a=label(y)
    total=cost+probe['cost']+process_time()-t
    np.savez(f'fresh/{mode}{k}{g}{n}.npz',R=r,V=V,A=adj,L=l,M=a,cost=cost,total=total,beta=beta,E=E,fields=np.array(f))
    print(job,np.round([beta,cost,total,np.max(E),np.sum(abs(l)),np.sum(abs(a))],5),flush=True)
def refjob(job):
    g,k,j,p,I=job
    t=process_time()
    x,z=solver2(k,g)(fresh[j][p],I)
    v=reduce(op(g).mesh,x[2])
    return [*job,process_time()-t,max(z[1:6]),z[6],z[7],*v],project(x[[0,2]],op('F').mesh).astype('f4') if g=='X' else None
def refer(n):
    a=[];maps=[]
    with Pool(n) as p:
        for g in 'FX':
            v=np.full((2,4,2,5,9),np.nan)
            jobs=product([g],range(2),range(4),range(2),curr[J])
            for row,f in p.imap(refjob,jobs):
                _,k,j,i,I=row[:5];v[k,j,i,curr.tolist().index(I)]=row[-9:]
                a.append(row)
                if f is not None:maps.append(f)
            pd.DataFrame(a,columns=ref46.cols).to_csv('fresh/reference.csv',index=False)
            np.save('fresh/'+g+'.npy',v)
            print(g,len(a),flush=True)
        np.save('fresh/refstates.npy',np.array(maps))
def adapt(n):
    import fine46
    fine46.trial=refjob
    v=np.load('fresh/X.npy')
    jobs=[]
    for k,V in enumerate(v):
        t=label(contrast(V));r=roots(V,J)
        jobs.extend([(k,j,s,V[j],r[j,s]) for j,s in zip(*np.where(t))])
    with Pool(n) as p:out=p.map(fine46.scan,jobs,chunksize=1)
    pd.DataFrame([o[0] for o in out],columns='k j s lo hi flo fhi calls changes'.split()).to_csv('fresh/brackets.csv',index=False)
    pd.DataFrame(sum([o[1] for o in out],[]),columns='k j s I contrast cpu residual Wmin'.split()).to_csv('fresh/adapt.csv',index=False)
if __name__=='__main__':
    if 'pred' in sys.argv:
        for k in range(2):acquire(k)
        compute_one()
        with Pool(2,maxtasksperchild=1) as p:
            jobs=[(k,g,n,mode) for k in range(2) for g,n,mode in [('F',12,'near'),('Z',12,'near'),('X',8,'near'),('Z',12,'low'),('F',12,'low')]]
            p.map(predict_case,jobs,chunksize=1)
    if 'ref' in sys.argv:refer(int(sys.argv[-1]))
    if 'brackets' in sys.argv:adapt(int(sys.argv[-1]))
