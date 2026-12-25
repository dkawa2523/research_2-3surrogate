from fresh46 import *
from subobs.integrals import integrate
from functools import lru_cache
G.update({'W':(18,18,24,8,7),'U':(16,18,24,8,7),'P':(20,18,24,8,7),'T2':(18,18,32,8,7),'S':(18,15,24,8,7),'V':(20,18,32,8,7),'Yref':(26,18,48,8,7)})
design.grids.update(G)
def prep(k,g,steps,mode,folder='pilot'):
    f=np.load(f'{folder}/record{k}.npz')
    x=f['a'];c=f['ca'].item();l=k%2;lib=[A,B][l]
    if mode=='pair':
        u=f['h'];c+=f['ch'].item()
    t=process_time()
    if mode=='one':
        lo,hi=allowed(l,x)
        b=(lo+hi)/2;q=lib.qof(x,b).clip(min=0);u=synthetic(l,b,q)
    elif mode=='pair':
        b=reciprocal.beta([u,x])[0];q=lib.qof(u,b).clip(min=0)
    m=Mesh(*G[g][:2],1);v=remap(np.concatenate([u,q[None]]),m)
    cls=lambda *args:Lift(*args,g,m)
    build=FunctionType(implicit.__code__,dict(implicit.__globals__,Audit=cls))
    sol=build([v[:4]],b,lambda y:rt.symbol(y,l),0.,v[4],steps=steps,w=3)[0]
    return sol,c+process_time()-t,b
def root4(v):
    r=[]
    for d,l in zip(contrast(v).reshape(-1,8,4),v.mean(-3)[...,-1].reshape(-1,4)):
        r.append([rootone(curr[J],w,l) for w in d])
    return np.array(r).reshape(*v.shape[:-3],8)
def pilot(job):
    k,g,n=job
    a,c,b=prep(k,g,n,'pair')
    print('setup',job,c,flush=True)
    v=[];t=process_time()
    for row in fresh:
        for d in row:
            for i in J:
                s=a[[0,2,2,1,1][i]];p,y=s.run(d,curr[i]);v.append(p)
    cpu=c+process_time()-t
    V=np.array(v).reshape(4,2,4,*v[0].shape)
    z=np.stack([integrate(V,shift=t/128) for t in range(1,16,2)])
    ref=np.load('pilot/rotY.npy')[k]
    lab=label(contrast(ref));w=lab!=0
    err=np.abs(root4(z)-root4(ref))[w]*1000
    print(job,'CPU',round(cpu,3),'mae/max',np.nanmean(err),np.nanmax(err),'label',np.sum(lab!=label(contrast(z))),flush=True)
    np.savez('pilot/%d%s%d.npz'%job,v=z,ref=ref,cpu=cpu)
if __name__=='__main__':
    with Pool(3,maxtasksperchild=1) as pl:pl.map(pilot,[(0,g,10) for g in ['W','U','P','S','T2','X']]+[(1,g,10) for g in ['W','U','P','S','T2','X']],chunksize=1)
