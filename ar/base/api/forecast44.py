from runner44 import *
import sys
from pathlib import Path
from scipy.optimize import brentq
from itertools import product
def rootpoly(I,d,modo):
    if not np.isfinite(d).all() or d[0]*d[-1]>=0:return np.nan
    x=np.log(I) if modo else 1./I
    f=np.polyfit(x,d,len(I)-1)
    k=np.flatnonzero(d[1:]*d[:-1]<=0)[0]
    lo=I[k];hi=I[k+1]
    if abs(d[k])<1.e-10:return lo
    if abs(d[k+1])<1.e-10:return hi
    return brentq(lambda t:np.polyval(f,np.log(t) if modo else 1/t),lo,hi)
def bracket(v,p=1):
    # v: shape (two placements, 3 or 4 currents, 9 measurements)
    I=np.array([6.,10.,17.] if v.shape[1]==3 else [6.,8.,10.,17.])
    D=contrast(v);L=v[:,:,-1].mean(0)
    switch=L[-2]/L[0]>(10./6.)**3
    use=switch if p==1 else p==2
    if use:D=D*(L/I**2)
    return np.array([rootpoly(I,row,use) for row in D])
def roots44(V):
    return np.array([[bracket(v,p) for v in V] for p in range(3)])
def prioritized(V,R):
    strong=label(contrast(V))!=0
    risk=np.nansum(abs(R[0]-R[2])*strong,axis=-1)
    return int(np.argmax(risk))
def run(job):
    a,name,source,N=job
    raw=np.load(f'lab/{source}{a}.npz')
    tic=process_time()
    rec=raw['X']
    if name=='nom':
        rec=np.array([compute(centre,*shots[2])[0]])
        acq=0.
    else:acq=raw['cpu'][[0,1] if name in ['pair','local2'] else [0,2] if name=='inner' else [0]].sum()
    rule=(np.nan,np.nan,0)
    if name in ['one','pair']:
        rule=interval(data(rec[0],op('ax').mesh),op('ax').mesh)
    sol,t,fit=prep(rec,name)
    pre=process_time()-tic
    v=[];e=[];fields=[];tc=[]
    for j in range(N):
        for I in currents:
            start=process_time()
            y,z,h=solvepair(sol,t,j,I)
            tc.append(process_time()-start)
            v.append(y);e.append(z);fields.append(h.astype('f4'))
    tic=process_time()
    v=np.array(v).reshape(N,3,2,9).transpose(0,2,1,3)
    E=np.array(e).reshape(N,3,2,4)
    D=contrast(v);B=roots44(v)
    chosen=prioritized(v,B)
    decision=process_time()-tic
    u=[];e4=[];tc4=[];b4=[]
    for j in [chosen]+[i for i in range(N) if i!=chosen]:
        start=process_time()
        y,z,_=solvepair(sol,t,j,8.)
        comb=np.concatenate([v[j,:,:1],y[:,None,:],v[j,:,1:]],axis=1)
        b4.append([bracket(comb,p) for p in range(3)])
        tc4.append(process_time()-start)
        u.append(y);e4.append(z)
    perm=np.argsort([chosen]+[i for i in range(N) if i!=chosen])
    tc4=np.array(tc4)[perm];B4=np.array(b4)[perm].transpose(1,0,2)
    cost=acq+pre+sum(tc)+decision
    print(a,name,source,'min',round(cost,3),'choose',chosen,'onepair',round(cost+tc4[chosen],3),'all',round(cost+sum(tc4),3),'energy',round(E[...,0].max(),4),'roots',np.sum(abs(label(D))),flush=True)
    np.savez(f'forecast/{source}{a}_{name}.npz',acq=acq,pre=pre,tc=tc,decision=decision,cost=cost,tc4=tc4,j=chosen,D=D,B=B,B4=B4,E=E,V=v,extra=np.array(u)[perm],E4=np.array(e4)[perm],fields=fields,fit=fit,beta=t[0],rule=rule)
if __name__=='__main__':
    source=sys.argv[1];N=int(sys.argv[2]);names=sys.argv[3:]
    with Pool(6,maxtasksperchild=1) as pl:
        pl.map(run,[(i,k,source,N) for i,k in product(range(len(cases) if source!='fly' else 2),names)],chunksize=1)
