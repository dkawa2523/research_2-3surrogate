"""Prospective NL45. Single controlled power state versus three, matched/extra/old observations."""
from bounds45 import *
from targets import make
from itertools import product
import physics,sys
from transport import flight
configs=[
((24,39,54),15,29,43,79,16,(8,151)),
((26,42,55),20,31,39,75,13,(25,166)),
((27,40,53),24,31,41,81,14,(19,136)),
((25,39,53),17,32,42,83,14,(14,173)),
((28,42,56),22,32,45,80,15,(38,150)),
((26,40,54),17,30,38,79,13,(28,141)),
((36,51,66,81),33,29,40,74,15,(10,165)),
((59,78,97),41,31,42,84,15,(20,153))]
devices=[make(*s) for s in configs]
pw=np.array([.45,.72,1.12])
def critical_point(w,y):
    x=np.log(np.array(w)/.72)
    a,b,c=np.polyfit(x,y,2)
    ok=(a>0 and x[0]<-b/(2*a)<x[-1])
    return np.array([.72*np.exp(-b/(2*a)),c-b*b/(4*a),a]) if ok else np.full(3,np.nan)
def approximate_axis(l,beta,q,w):
    class Op:
        def __init__(self,m):self.base=flight.operator(m,l)
        def net(self,r):return self.base.net(r)+q*r
        def solve(self,C,src,prev,tol):return self.base.solve(C+q,src,prev,tol)
    local=dict(vars(rt),operator=lambda m,i:Op(m))
    funcs={f.__name__:FunctionType(f.__code__,local,f.__name__,f.__defaults__) for f in (rt.groups,rt.check)}
    run=FunctionType(space['compute'].__code__,dict(vars(physics),**funcs),'eval',space['compute'].__defaults__)
    return run((l,beta),base,6.,'ax',target=w)[0]
def prep(l,i,mode):
    lib=[A,B][l]
    if mode=='low':
        v=np.load(f'ax/{l}{i}.npz')
        x=v['R'][0];cost=v['C'][0]
        t=process_time();lo,hi=allowed(l,x)
        if lo>hi+1.e-6:raise ArithmeticError((l,i,lo,hi))
        b=(lo+hi)*.5;q=lib.qof(x,b);cost+=process_time()-t
    elif mode in ['candidate','prior']:
        # Conditional on knowing the endpoint beta values, use no record other than common 7.5 A.
        v=np.load(['twins/rec0.40.npz','confirm/rec0.45.npz'][l])
        hi=v['X'][0];cost=v['cpu'][0]
        t=process_time()
        b=lib.Bpair[i] if mode=='candidate' else np.mean(lib.Bpair)
        q=lib.qof(hi,b);cost+=process_time()-t
    else:b,q,x,cost=law(l,i,mode)
    tic=process_time()
    if q.min() < -5:raise ValueError((q.min(),l,i,mode))
    q=q.clip(min=0)
    if mode in ['prior','candidate','pair']:x=approximate_axis(l,b,q,.72)
    h=tool(l,b,q,x)
    return h,cost+process_time()-tic,b,q
def run(job):
    l,i,mode=job
    h,pre,b,q=prep(l,i,mode)
    tic=process_time()
    records={};fields=[];times=[]
    for k in [1,0,2]:
        rows=[]
        for dev in devices:
            pair=[]
            for d in dev:
                a,f=solve(h,d,pw[k],8)
                pair.append(a)
                if k==1:fields.append(f.astype('f4'))
            rows.append(pair)
        records[k]=np.array(rows);times.append(pre+process_time()-tic)
    R=np.stack([records[k] for k in range(3)],axis=2)
    T=np.apply_along_axis(lambda y:critical_point(pw,y),2,R[...,0])
    times[-1]=pre+process_time()-tic
    print(job,np.round(times,3),b,q.min(),q.max(),np.round(T[...,1].ravel(),4),np.round(T[...,0].ravel(),4),'E',R[...,2].max(),flush=True)
    np.savez(f'result/{mode}{l}{i}.npz',T=T,R=R,timing=times,pre=pre,b=b,q=q,fields=np.array(fields).reshape(8,2,2,12,18,32))
def decision():
    rows=[]
    for l in range(2):
        z=[np.load(f'result/candidate{l}{i}.npz') for i in range(2)]
        a,b=[x['R'][...,1,0] for x in z]
        for j,k in product(range(8),range(2)):
            t=(a[j,k]+b[j,k])/2
            rows.append([l,j,k,a[j,k],b[j,k],t,abs(a[j,k]-b[j,k])*.5,(a[j,k]-6)*(b[j,k]-6)<0,sum(x['timing'][0] for x in z)])
    df=pd.DataFrame(rows,columns='l j k ca cb trigger half split cost'.split())
    df.to_csv('result/prior.csv',index=False)
    print(df.groupby('l')[['half','cost']].agg(['min','max']),df.split.sum(),flush=True)
if __name__=='__main__':
    if 'design' in sys.argv:decision()
    else:
        modes=sys.argv[1:]
        jobs=[(l,i,mode) for mode in modes for l in range(2) for i in (range(1) if mode=='prior' else range(2))]
        with Pool(3,maxtasksperchild=1) as pl:pl.map(run,jobs,chunksize=1)
