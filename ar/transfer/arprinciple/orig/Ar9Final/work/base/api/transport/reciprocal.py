"""Reciprocity estimates beta without knowing the action, eigenvectors or boundary of Q."""
import numpy as np
import physics as p
from scipy.sparse.linalg import spsolve

def parts(x,m):
    n,T,P,u=x
    S,a,b,l=p.factors(n,T,u,p.centre)
    W=p.surface(m,p.centre)
    D=p.centre[3]
    Y=S-l*u-(D*m.div(m.faces(u))+W*u)/m.v
    A=p.graph(m,D*m.g,W+m.v*(l+a+b))
    cd=spsolve(A,np.column_stack(((m.v*(a*u-Y)).ravel(),(m.v*S).ravel())))
    # Return volume-scaled vectors so standard dot products have the FV weight.
    return np.vstack((Y.ravel(),cd.T))*m.sv.ravel()

def combine(first,second):
    y,c,d=first
    z,b,h=second
    den=y@h-z@d
    scale=np.linalg.norm(y)*np.linalg.norm(h)+np.linalg.norm(z)*np.linalg.norm(d)
    return ((z@c-y@b)/den if den!=0 else np.nan,abs(den)/scale if scale else 0.)

def beta(X,g='ax'):
    m=p.op(g).mesh
    return combine(parts(X[0],m),parts(X[1],m))

def test(job):
    from transport.flight import solve
    import transport44 as rt
    from time import process_time
    line,B,ext=job
    m=p.op('ax').mesh
    records=[]
    for j in [2,1,0,4,5,3]:
        try:
            x,_=(solve if ext else rt.solve)(line,*p.shots[j],beta=B)
        except ArithmeticError:
            x=np.full((4,*m.shape),np.nan)
        records.append(x)
    X=np.array(records)
    seed=440021
    rng=np.random.default_rng(seed)
    trials=96
    eps=rng.standard_normal((trials,*X.shape))
    names=['13','4.6','inner','outer','17']
    rows=[]
    tag='flight' if ext else 'spectral'
    path='transport/cal_%s%d_%d.npz'%(tag,line,int(10*B))
    outputs=[]
    for sd in [0.,1.e-6,1.e-5,1.e-4,1.e-3]:
        start=process_time()
        arr=[]
        for e in eps[:trials if sd else 1]:
            r=[parts(x,m) if np.isfinite(x).all() else np.full((3,m.v.size),np.nan) for x in X*(1+sd*e)]
            arr.append([combine(r[0],a) for a in r[1:]])
        cpu=process_time()-start
        vals=np.stack(arr)
        outputs.append(vals if sd else np.tile(vals,(trials,1,1)))
        for j,name in enumerate(names):
            x,rel=vals[:,j].T;err=abs(x-B)
            rows.append([tag,line,B,name,sd,len(err),np.median(x),np.median(rel),np.median(err),np.quantile(err,.9),err.max(),np.mean((x<.3)|(x>.7)|~np.isfinite(x)),np.mean(err<.01),cpu/len(vals)])
    np.savez(path,X=X,values=outputs)
    return rows

if __name__=='__main__':
    from multiprocessing import Pool
    from itertools import product
    import pandas as pd
    with Pool(2) as pl:rows=sum(pl.map(test,product([0,1],[.4,.5,.6],[False,True]),chunksize=1),[])
    tab=pd.DataFrame(rows,columns='model line beta second relative_sd reps median_beta median_den med_abs q90_abs max_abs invalid hit01 cpu_per6'.split())
    tab.to_csv('transport/reciprocal.csv',index=False)
    print('clean',tab[tab.relative_sd==0].groupby(['model','second'])[['max_abs','median_den']].agg(['min','max']))
    print('noise',tab.groupby(['model','relative_sd','second'])[['med_abs','invalid','hit01']].median().to_string())
