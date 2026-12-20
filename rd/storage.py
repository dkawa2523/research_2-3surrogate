"""Exploratory positive test after the pair study. Single existing solve, conditional on native flux access."""
from design import *
from score import targets,check
def via_flux(u,j):
    c=j/(u[:-1,0]-u[1:,0])
    return combine(c,u)
def simulate():
    check()
    rows=[];results=[]
    T=targets()
    for seed in seeds:
        for d in [1,4,8]:
            m=props(seed,d);t=solve(m)
            j=m[0]*(t[:-1,0]-t[1:,0])
            for method in ['third','flux']:
                for dtype in ['float64','float32','float16']:
                    z=t[:,:3] if method=='third' else np.column_stack((t[:,:2],np.r_[j,0.]))
                    buf=z.astype(dtype).tobytes()
                    v=np.frombuffer(buf,dtype).astype(float).reshape(n,3)
                    with np.errstate(all='ignore'):
                        a=triplet(v) if method=='third' else via_flux(v[:,:2],v[:-1,2])
                    x=np.concatenate(a)
                    ok=(np.isfinite(x)&(x>0)).all()
                    lo,hi=ranges(d)
                    inside=((x>lo)&(x<hi)).all()
                    stat=[seed,d,method,dtype,len(buf),int(ok),int(inside)]
                    er=norm(x/np.concatenate(m)-1)/np.sqrt(3*n-1) if ok else np.nan
                    rows.append(stat+[er])
                    for b in [0,16,31]:
                        for name,l,f in T:
                            err=np.nan
                            if ok:
                                v0=solve(m,l,b)*f;v1=solve(a,l,b)*f
                                err=norm(v1-v0)/norm(v0)
                            results.append(stat+[b,name,err])
    r=pd.DataFrame(rows,columns='seed d method dtype bytes positive inside coef_rms'.split())
    r.to_csv('data/storage.csv',index=False)
    e=pd.DataFrame(results,columns='seed d method dtype bytes positive inside depth target err'.split())
    e.to_csv('data/errors.csv.gz',index=False,compression='gzip')
    print(r.groupby(['dtype','method','d']).agg(n=('positive','sum'),physical=('inside','sum'),rms=('coef_rms','median')))
    # Never count failed trials as hits.
    a=e.query('depth==31 and target=="mask"').copy()
    print(a.groupby(['dtype','method','d']).agg(err=('err','median'),p90=('err',lambda x:x.quantile(.9)), hits=('err',lambda x:sum(x<.01))))
    print(e.groupby(['dtype','method']).agg(err=('err','median'),p90=('err',lambda x:x.quantile(.9)), hits=('err',lambda x:sum(x<.01))))
if __name__=='__main__':simulate()
