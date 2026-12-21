"""Offline interventions to test the physical mechanism, never used for prediction.
For each context keep the first part, first current pattern and each distinct
drive height. Replace only TM-inferred transverse host conductivity.
"""
from factor21 import cached, Pool, pd, data, A, physical, N, inflate, spatial, checks, norm, power
import numpy as np

def experiment(t):
    c,b,idx=t
    J,_,tags=cached(idx)
    F=spatial.current(N,J,b)
    actual=physical(c); te=data(A,c,'te'); tm=data(A,c,'tm')
    def P(w):
        S=inflate(tags,w)
        E,_=spatial.solve_sigma(F,S,tol=1e-9)
        assert checks(N,J,b,E,S)['res']<1.1e-9
        return power(E,S)
    ref=P(actual)
    def loss(w):return 100*norm(P(w)-ref)/norm(ref)
    out=dict(material=c,b=b,idx=idx,base=loss(tm))
    for name,center,width,source in [('sheet',b,0,actual),('near',b,1,actual),('far',b+(-6 if b>=12 else 6),1,actual),('near_te',b,1,te),('host_te',12,11,te),('host',12,11,actual)]:
        ix=slice(center-width,center+width+1)
        w=tm.copy(); w[0,ix]=source[0,ix]
        out[name]=loss(w)
    return out

if __name__=='__main__':
    d=pd.read_csv('factor21_height.csv')
    d=d[d.drive==d.part].drop_duplicates(['material','b'])
    with Pool(3) as pool:
        rows=pool.map(experiment,zip(d.material,d.b,d.part),chunksize=2)
    t=pd.DataFrame(rows)
    assert len(t)==79
    assert np.max(abs(t.base-d.fine_tm.to_numpy()))<1e-7
    t.to_csv('factor21_local.csv',index=False)
    print(t.mean())
    print((t.iloc[:,4:].lt(t.base,axis=0)).sum())
