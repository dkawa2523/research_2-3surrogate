"""Paired factorial diagnostics on old v20 designs; no unseen templates are used.
Run from the v20 run directory. All errors in percentage points.
"""
from design import A, cases, context, inputs, data, fast, field
from make import physical
from solve import checks
from records import inflate, N
from model import norm, power, Pool
import spatial
import pandas as pd
from functools import lru_cache

cached = lru_cache(None)(inputs)
def entry(arg):
    c, h, j = arg[:3]
    J,b,_ = cached(j)
    if len(arg)==4: b=cached(arg[3])[1]
    tags = cached(h)[2]
    F = spatial.current(N, J, b)
    residuals = []
    def exact(profile):
        S=inflate(tags,profile)
        E,_=spatial.solve_sigma(F,S,tol=1e-9)
        residuals.append(checks(N,J,b,E,S)['res'])
        return power(E,S)
    ref=exact(physical(c))
    out = dict(material=c, part=h, drive=j, panel=context(h))
    if len(arg)==4: out.update(height_index=arg[3], b=b)
    for obs in ('te','tm'):
        p=data(A,c,obs)
        H=power(*field((J,b,tags),p,fast))
        Q=exact(p)
        for name,Y in [('fine',Q),('fast',H)]:
            out[f'{name}_{obs}']=100*norm(Y-ref)/norm(ref)
    out['res']=max(residuals)
    assert out['res']<1.1e-9
    return out

if __name__ == '__main__':
    cr=range(4,28)
    ids={c:[i for i in cases if context(i)==c] for c in cr}
    # Factor-exchange in every original quartet, plus fixed two quartets for isolated
    # cross-material attribution. Deduplicate shared (material,part,drive) triples.
    args=[(c,h,j) for c in cr for p in sorted({c,14,15}) for h in ids[p] for j in ids[p]]
    with Pool(3) as pool:
        d=pd.DataFrame(pool.map(entry,args,chunksize=2))
    assert len(d)==1120
    for k in ('fine','fast'):
        d[k]=d[k+'_te']-d[k+'_tm']
    d.to_csv('factor21.csv',index=False)
    print('maxres',d.res.max())
    shared=d[(d.material==d.panel)&(d.part==d.drive)].set_index('part')
    old=pd.read_csv('results.csv')
    for obs in ('te','tm'):
        vals=old.query('obs==@obs').set_index('i').P
        assert len(shared)==len(vals)==96
        delta=abs(shared['fast_'+obs]-100*vals).max()
        print(obs, 'largest pp discrepancy from original diagonal:',delta)
        assert delta<1e-6
