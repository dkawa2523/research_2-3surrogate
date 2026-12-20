"""A post-hoc comparison on v14 inputs. Run python compare15.py [path/to/v14/pack]."""
import os, sys
sys.dont_write_bytecode=True
from pathlib import Path
from time import perf_counter_ns as ns
from multiprocessing import Pool
HERE=Path(__file__).resolve().parent
PACK=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parent.parent/'research14'/'pack'
sys.path.insert(0,str(PACK))
from fit14 import (np,pd,cfg,bl,source,source_fields,keysother,tempfit,analytic,model,fe,
                   weights,direct_integrated,caps,integrated14,integrals,q64,basis,compile_op)
from study import encode,unpack,drop
from heat import norm,dctn,kernel
from scipy.optimize import isotonic_regression
from budget14 import evaluate,interval

# The prior 8-mode KRR baseline, adapted to the native 72-cell radial mesh.
V,q,L=basis(72,7)
lam=np.r_[0.,L]
assert min(abs(q))>1e-6
# Precompute the shared linear map from the 8 measured responses to 64 target nodes.
X,K=kernel((np.diag(q),q,lam),alpha=1e-8,shift=10.)
W8=X@K(q64)
names=['KRR256','KRRfull','fit47','known','oracleKRR']
tasks=['FE1','hidden']
def store(name,y):
    if name=='fit47':return tempfit(y)
    T=y@V/q
    return encode(T,'krr') if name=='KRR256' else T
def transfer(T,b):
    # Same isotonic regularization and reciprocal depth extension as study.krr_transfer.
    m=T[:,0]
    ratio=np.stack([isotonic_regression(z/m,increasing=False).x for z in T.T],axis=1)
    u=np.clip(ratio,1.e-4,1.)*m[:,None]
    H=np.vstack([1./u[0],1./u[0]+np.cumsum(drop(m)[:-1,None]/(u[:-1]*u[1:]),axis=0)])
    return u*u[b]*H[np.minimum(np.arange(48),b)]
def prepare(name,payload,b):
    if name=='fit47':return analytic(payload,b)
    if name in ('known','oracleKRR'):
        m,a=payload;s=len(a)//47
        if name=='known':return compile_op(fe(m,a,q64,s*b,scheme='exact')[::s])
        return compile_op(fe(m,a,lam,s*b,scheme='exact')[::s]@W8)
    T=unpack(payload,'krr') if name=='KRR256' else payload
    return compile_op(transfer(T,b)@W8)
def inputs(key,t):
    y=source(key,t);p={k:store(k,y) for k in names[:3]}
    assert len(p['KRR256'])==len(p['fit47'])==256 and p['KRRfull'].nbytes==3072
    p['known']=p['oracleKRR']=model(key,t=='hidden')
    return y,p
def check():
    y,p=inputs(keysother()[0],'FE1')
    for b in bl:
        T=transfer(unpack(p['KRR256'],'krr'),b)
        A,K=kernel((T*q,q,lam),alpha=1e-8,shift=10.)
        assert norm(T@W8-A@K(q64))/norm(T@W8)<1e-9
def job(key):
    rows=[]
    W=weights(cfg,None)
    fs=[dctn(x,norm='ortho').ravel() for x in source_fields()]
    for t in tasks:
        _,payload=inputs(key,t)
        s=1+int(t=='hidden')
        truth=direct_integrated(payload['known'],[s*b for b in bl])[caps[-1]][:,::s]
        for j,b in enumerate(bl):
            for method in names:
                U,w=prepare(method,payload[method],b)
                A=U@(w@W);G=truth[j]
                for i,f in enumerate(fs):
                    err=norm((A-G)*f)/norm(G*f)
                    rows.append([key[1],key[2],t,method,b,i,err])
    return rows
def accuracy():
    integrated14.size2=cfg;integrals.cache_clear();integrals()
    rows=[]
    with Pool(3) as pool:
        for i,r in enumerate(pool.imap(job,keysother())):
            if i%4==0:print(i,'of 20',flush=True)
            rows+=r
    a=pd.DataFrame(rows,columns='family seed task method b type error'.split())
    a.to_csv(HERE/'measured.csv',index=False)
    val=PACK/'data/robust.csv'
    if val.exists():
        ref=pd.read_csv(val).query('method=="integralNN"')
        tt=a.query('method=="fit47"').merge(ref,on=['family','seed','task','b','type'])
        dif=(tt.error_x-tt.error_y).abs().max()
        print('v14 comparison',len(tt),dif)
        assert len(tt)==240 and dif<1e-11
    print(a.groupby(['task','method']).error.quantile([.5,.9]).unstack().mul(100))
    return a
def timing():
    rng=np.random.default_rng(2837)
    W=weights(cfg,None)
    data=[inputs(key,t) for key in keysother() for t in tasks]
    heat=source_fields();rows=[]
    for rep in range(-20,240):
        y,p=data[rep%40];b=bl[rep%3];f=heat[(rep//40)%2]
        for k in rng.permutation(names):
            start=ns()
            buf=store(k,y) if k in names[:3] else p[k]
            t=ns()
            op=prepare(k,buf,b);t2=ns()
            pred=evaluate(op,f,W);t3=ns()
            if rep>=0:
                rows.append([rep,tasks[rep%2],k,(t-start)/1000 if k in names[:3] else None,
                             (t2-t)/1000,(t3-t2)/1000,(t3-t)/1000])
    d=pd.DataFrame(rows,columns='rep task method encode prepare warm predict'.split())
    d.to_csv(HERE/'timing.csv',index=False)
    print(d.groupby(['task','method']).median().round(2))
def main():
    check();accuracy();timing()
if __name__=='__main__':main()
