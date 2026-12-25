"""Conservative, transversely modified thermal diffusivity, no change to D, walls or RF."""
from last50 import last
from refine50 import *
import physics
from dataclasses import replace
from functools import lru_cache
@lru_cache(None)
def edgeweight(m,a):
    w=np.ones_like(m.g)
    if m.nt>1:
        idx=m.edges[-1][0]
        r=m.r[(idx//m.nt)%m.nr]
        w[-len(idx):]+= (a-1)*r**2/(r**2+(.15*R)**2)
    assert w.min()>0
    return w
raw=inspect.getsource(physics.compute)
chk=inspect.getsource(physics.check)
assert chk.count('face(m,K*n)')==raw.count('face(m,K*n)')==1
def patched(text):
    return text.replace('face(m,K*n)','face(m,K*n)*edgeweight(m,a51)')
def switch(a):
    physics.__dict__.update(a51=a,edgeweight=edgeweight)
    exec(patched(chk),physics.__dict__)
    exec(patched(raw),physics.__dict__)
    model49.exact.cache_clear()
def sample(x):
    a,k,m,I,p=x
    switch(a)
    return [a,*single((k,8,m,I,p))]
def compute_nodes():
    dest=Path('world');dest.mkdir(exist_ok=True)
    fn=dest/'nodes.csv'
    table=pd.read_csv(fn,float_precision='round_trip').values.tolist() if fn.exists() else []
    done={tuple(v[:6]) for v in table}
    jobs=[(a,k,m,I,p) for k,m,a,I,p in product(ks[1:],[14,6],[.5,2.],angles,[0,1]) if (a,k,8,m,I,p) not in done]
    with Pool(6) as pool:
        for v in pool.imap_unordered(sample,jobs):
            table.append(v)
            if len(table)%10==0 or len(table)==400:
                temp=fn.with_suffix('.new')
                pd.DataFrame(table,columns=['a']+columns).sort_values(['a','k','m','I','p']).to_csv(temp,index=False)
                temp.replace(fn); print(len(table),v[:9],flush=True)
if __name__=='__main__':compute_nodes()
