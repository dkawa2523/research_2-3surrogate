"""Finite-volume plasma with isotropic thermal conductivity. n in 1e17 m^-3."""
from world51 import *
import branch,time
from time import process_time
from functools import lru_cache
from multiprocessing import Pool
out=Path('save52');out.mkdir(exist_ok=True)
meshax=(18,12,1,9,0)
msh=[(14,9,24,5,5),(22,15,40,7,14),(26,18,48,8,16),(18,12,32,6,9)]
@lru_cache(3)
def build52(shape):
    return physics.op("ax") if shape==meshax else refb.makeop(shape)
def patched52(src):
    assert src.count('face(m,K*n)')==1
    return src.replace('face(m,K*n)','face(m,K*n*fac52(n))')
def solve(k,law,d,I,shape=meshax,W=False,tol=5e-9):
    setup(k);a,c,p=law
    em=build52(shape)
    model49.emop=lambda g:em
    physics.fac52=lambda n:1-a/(1+(c/n)**p)
    exec(patched52(chk),physics.__dict__)
    fn=exact(k,'52',W)
    run=fn.__closure__[list(fn.__code__.co_freevars).index('fn')].cell_contents
    ns=dict(run.__globals__)
    exec(patched52(branch.src if W else raw),ns)
    for alpha in [.79,.5,.32]:
        try:
            x,z=ns["compute"](media[k][:2],d,6. if W else I,"52",tol=tol,relax=alpha,**(dict(target=I) if W else {}))
            if not (max(z[1:6])<1e-6):raise RuntimeError(z)
            return x,z
        except Exception as exc:msg=repr(exc)
    raise RuntimeError((k,law,d,I,msg))
def dist(x,y,m):
    norm=lambda a:np.sqrt((m.v*a**2).sum(axis=(-1,-2,-3)))
    return 200*norm(x-y)/(norm(x)+norm(y))
laws=[(0.,5.,2.),(.5,5.,2.),(.25,5.,2.),(.5,8.,1.),(.5,8.,3.),(.5,2.,2.)]
probes=[("Pw",base,.72,True),("b7",base,7.5,False),("b13",base,13.,False),("b17",base,17.,False),("i7",physics.inner,7.5,False),("o7",physics.outer,7.5,False),("i17",physics.inner,17.,False),("o17",physics.outer,17.,False)]
def axis52(job):
    k,idx=job
    name,d,I,W=probes[idx]
    m=build52(meshax).mesh
    vals=[];rows=[];ref=np.load('design49/rec%d.npz'%k)
    for i,law in enumerate(laws):
        t=process_time()
        try:x,z=solve(k,law,d,I,W=W,tol=2e-9)
        except Exception as e:
            print(str(e)[:275],flush=True)
            if i==0:return []
            continue
        cost=process_time()-t
        if i==0:x0=x
        v=dist(x0,x,m)
        g=max(dist(x,ref[['a','h'][idx]],m)) if i==0 and idx<2 else np.nan
        vals.append(x)
        rows.append([k,idx,name,i,cost,z[0],max(z[1:6]),g,x[0].max(),z[6],*v,max(v)])
    if len(rows)==len(laws):np.savez_compressed(out/f'obs{k}_{idx}.npz',X=np.stack(vals))
    return rows
if __name__=='__main__':
    with Pool(5) as pool:
        rows=sum(pool.map(axis52,product([16,17,19,21,24],range(len(probes))),chunksize=1),[])
    df=pd.DataFrame(rows,columns='k idx name i cpu it res old nmax W n T P U max4'.split())
    df.to_csv(out/'axis.csv',index=False)
    print(df.query('i==1').pivot(index='k',columns='name',values='max4').round(4))
    print(df.query('i==0').pivot(index='k',columns='name',values='nmax').round(4))
    print(df.old.max())
