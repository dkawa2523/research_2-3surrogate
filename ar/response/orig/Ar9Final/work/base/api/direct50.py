from choices50 import *
from functools import lru_cache
@lru_cache(2)
def op50(m):
    return refb.makeop(H if m==14 else X)
columns='k j m I p relax it res W cpu'.split()+[f'd{i}' for i in range(9)]
def single(key):
    k,j,m,I,p=key
    t=process_time()
    setup(k)
    em=op50(m)
    model49.emop=lambda g:em
    f=model49.exact(k,'direct',False)
    run=f.__closure__[list(f.__code__.co_freevars).index('fn')].cell_contents
    for alpha in ([.5,.79,.32,.9] if k in (15,23) else [.79,.5,.32,.9]):
        try:
            x,z=run(media[k][:2],devices[j][p],I,'direct',relax=alpha,tol=3.e-9)
            return [*key,alpha,z[0],max(z[1:6]),z[6],process_time()-t,*reduce(em.mesh,x[2])]
        except Exception as ex:err=repr(ex)
    print('unavailable',key,err[:210],flush=True)
    return [*key,0.,-1,np.nan,np.nan,process_time()-t,*([np.nan]*9)]
def batch(tag,jobs,n=6):
    out=Path('ref/'+tag+'.csv')
    a=pd.read_csv(out,float_precision='round_trip').values.tolist() if out.exists() else []
    key=lambda r:tuple(round(y,10) for y in r[:5])
    seen={key(r) for r in a}
    pending=[]
    for job in jobs:
        if key(job) not in seen:
            pending.append(job);seen.add(key(job))
    print('start',tag,len(pending),flush=True)
    if not pending:return
    with Pool(n) as pool:
        for r in pool.imap_unordered(single,pending):
            a.append(r)
            if len(a)%4==0 or len(a)==len(seen):
                temp=out.with_suffix('.tmp')
                pd.DataFrame(a,columns=columns).sort_values(columns[:5]).to_csv(temp,index=False)
                temp.replace(out)
            if len(a)%20==0:print(tag,len(a),r[:8],flush=True)
def active():
    return [(k,j) for k in ks for j in js if k!=13 or j==4]
def nodes():
    jobs=[(k,j,m,i,p) for k,j in active() for m in [6,14] for i in [7.,17.,8.5,10.,13.] for p in [0,1]]
    batch('nodes',jobs)
if __name__=='__main__':nodes()
