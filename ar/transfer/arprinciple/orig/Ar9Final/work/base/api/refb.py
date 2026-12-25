"""Nonlinear coupled references using original NL49 equations. No fitting."""
from factor49 import *
import gc,sys
from pathlib import Path
from time import process_time
def measure(m,y):
    z=np.fft.irfft(np.fft.rfft(y)*np.sinc(np.arange(m.nt//2+1)/m.nt),n=m.nt)
    return np.r_[reduce(m,y),reduce(m,z)]
dcols=[f'd{i}' for i in range(9)]+[f'b{i}' for i in range(9)]
def makeop(shape):return FastEM(Mesh(*shape[:3]),*shape[3:])
def runone(task):
    k,j,p,I,nr,nz,nt,nk,mm=task
    shape=task[4:];start=process_time()
    d=geo[j][p] if k!=12 else edge49.getedge()[j][p]
    wall=media[k]
    model49.exact.cache_clear()
    em=makeop(shape);model49.emop=lambda g:em
    f=exact(k,'Q',False)
    run=f.__closure__[list(f.__code__.co_freevars).index('fn')].cell_contents
    for alpha in ([.3,.5,.79,.9,.2] if (k,j)==(11,2) else [.79,.5,.3,.9]):
        try:
            x,z=run(wall[:2],d,I,'Q',relax=alpha,tol=2.e-8)
            return [*task,alpha,z[0],max(z[1:6]),z[6],process_time()-start,*measure(em.mesh,x[2])]
        except Exception as ex:print('RETRY',task,alpha,str(ex)[:54],flush=True)
    print('FAIL',task,flush=True)
    return [*task,*([np.nan]*23)]
cols='k j p I nr nz nt nk m relax it residual W cpu'.split()+dcols
def run(tag,jobs,n=6):
    from multiprocessing import get_context
    saved=Path('rawb/'+tag+'.csv')
    a=pd.read_csv(saved) if saved.exists() else pd.DataFrame(columns=cols)
    keys=set(tuple(r) for r in a.dropna().iloc[:,:9].values)
    jobs=[key for key in dict.fromkeys(jobs) if key not in keys]
    print(len(jobs),'pending',flush=True)
    rows=a.dropna().values.tolist()
    with get_context('fork').Pool(n,maxtasksperchild=1) as pl:
        for x in pl.imap_unordered(runone,jobs):
            rows.append(x)
            df=pd.DataFrame(rows,columns=cols).sort_values(cols[:9])
            df.to_csv(saved,index=False)
            print(len(rows),x[:11],round(x[13],2),flush=True)
def paired(tag):
    d=pd.read_csv('rawb/'+tag+'.csv')
    keys=['k','j','I','nr','nz','nt','nk','m']
    a=d.query('p==0').set_index(keys);b=d.query('p==1').set_index(keys);idx=a.index.intersection(b.index)
    a=a.loc[idx];b=b.loc[idx]
    q=pd.DataFrame(index=idx)
    for prefix in 'db':
        for s in range(8):q[prefix+str(s)]=200*(b[prefix+str(s)]-a[prefix+str(s)])/(a.d8+b.d8)
    return q.reset_index()
if __name__=='__main__':
    cases=[(10,1,11.1923),(11,2,11.7766)]
    grids=[(22,15,40,7,h) for h in [14,16,18]]+[(26,18,48,8,h) for h in [12,16,20]]+[(30,21,56,10,18)]
    jobs=[(10,1,p,11.234,26,18,48,8,7) for p in range(2)]
    jobs+=[(k,j,p,I,*g) for g in grids for k,j,I in cases for p in range(2)]
    if 'run' in sys.argv:run('pilot',jobs,6)
    d=paired('pilot')
    print(d[['k','j','I','nr','nz','nt','nk','m','d2','d6','b2','b6']].round(6).to_string(index=False))
