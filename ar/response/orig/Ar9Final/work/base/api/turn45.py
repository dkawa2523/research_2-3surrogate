"""Prospective fixed-current contrast and inversion tests, high-power branch."""
from experiment45 import *
import runner44
from forecast44 import rootpoly,contrast,label
from runner44 import solvepair
import inspect
ids=[0,2,4,5]
curr=np.array([7.,8.5,10.,13.,17.])
subsets=[[0,2,4],[0,1,2,4],[0,1,2,3,4]]
def roots(v,J):
    y=v[:,:,J]
    I=curr[J];D=contrast(y);L=y[:,:,:,-1].mean(1)
    R=[]
    for j,d in enumerate(D):
        use=L[j,J.index(2)]/L[j,0]>(10./7.)**3
        if use:d=d*(L[j]/I**2)
        R.append([rootpoly(I,row,use) for row in d])
    return np.array(R)
def synthetic(l,b,q):
    # Same geometry and inferred physics as the common 7.5 A record. Do not use it in the low-only route.
    ns={}
    src=inspect.getsource(approximate_axis).replace("space['compute'].__code__","physics.compute.__code__").replace("space['compute'].__defaults__","physics.compute.__defaults__").replace("6.,'ax',target=w","7.5,'ax'")
    exec(src,globals(),ns)
    return ns['approximate_axis'](l,b,q,0.)
def estimate(l,i,mode):
    lib=[A,B][l]
    if mode=='low':
        v=np.load(f'ax/{l}{i}.npz');x=v['R'][0];cost=v['C'][0]
        tic=process_time();lo,hi=allowed(l,x);b=(lo+hi)*.5
        q=lib.qof(x,b);assert q.min()>-5
        q=q.clip(min=0);hi=synthetic(l,b,q)
    else:
        raw=np.load(['twins','confirm'][l]+'/rec%.2f.npz'%lib.Bpair[i])
        hi=raw['X'][0];cost=raw['cpu'][0]
        if mode=='near':
            v=np.load(f'ax/{l}{i}.npz');x=v['R'][0];cost+=v['C'][0]
        tic=process_time()
        b=reciprocal.beta([hi,x])[0] if mode=='near' else np.mean(lib.Bpair)
        q=lib.qof(hi,b).clip(min=0)
    sol,t,_=implicit([hi],b,lambda y:rt.symbol(y,l),0.,q,steps=12,w=3)
    return sol,t,cost+process_time()-tic
def forecast(job):
    l,i,mode=job;runner44.families=devices
    sol,t,pre=estimate(l,i,mode)
    Y=[];E=[];fields=[];tm=[]
    for I in curr:
        tic=process_time()
        runs=[solvepair(sol,t,j,I) for j in ids]
        v,z,f=zip(*runs);Y.append(v);E.append(z);fields.append(np.array(f).astype('f4'));tm.append(process_time()-tic)
    V=np.array(Y).transpose(1,2,0,3);tc=process_time()
    R=np.array([roots(V,J) for J in subsets]);nd=process_time()-tc
    cost=np.array([pre+sum(np.array(tm)[J])+nd for J in subsets])
    print(job,t[0],cost,np.max(np.array(E)[...,0]),np.sum(label(contrast(V))!=0),flush=True)
    np.savez(f'turn/{mode}{l}{i}.npz',cost=cost,V=V,R=R,pre=pre,tm=tm,decision=nd,fields=fields,E=E)
def screen():
    out=[]
    for l in range(2):
        u,v=[np.load(f'turn/near{l}{i}.npz') for i in [0,1]]
        # Screening across known candidate records; not for a single-medium method.
        y=label(contrast(u['V']));z=label(contrast(v['V']))
        for j,s in zip(*np.where((y==z)&(y!=0))):
            a,b=u['R'][:,j,s],v['R'][:,j,s]
            for stage in [1,2]:
                err=max(abs(a[stage]-a[stage-1]),abs(b[stage]-b[stage-1]))
                half=.5*abs(b[stage]-a[stage])
                out.append([l,j,s,stage+3,err,half,half>2*err])
    T=pd.DataFrame(out,columns='l j s n e h pass_test'.split());T.to_csv('turn/screen.csv',index=False)
    print(T.groupby(['l','n']).pass_test.agg(['mean','size','sum']))
if __name__=='__main__':
    with Pool(2,maxtasksperchild=1) as pool:pool.map(forecast,[(l,i,m) for m in ['near','low','prior'] for l in [0,1] for i in (range(1) if m=='prior' else range(2))],chunksize=1)
    screen()
