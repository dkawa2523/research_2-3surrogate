"""Compute finite-population effects on D = TE error minus TM error in points."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"): os.environ[key] = "1"
import numpy as np
import pandas as pd
from itertools import combinations

df=pd.read_csv('factor21.csv').sort_values(['material','part','drive'])
exchange=df[df.material==df.panel]
def cube(tbl,key):
    if key in ['fine','fast']:
        vals=tbl[key]
    else:
        k=key.split('_')[0]
        vals=tbl[k]/(tbl[k+'_te']+tbl[k+'_tm'])
    return np.asarray(vals).reshape(24,4,4)
def center(g,axis):
    return g-g.mean(axis=axis,keepdims=True)
def switch(v,margin):
    return (v.min(-1)<-margin)&(v.max(-1)>margin)
def ratios(g):
    a=g.mean((1,2),keepdims=True)
    h=g.mean(2,keepdims=True)-a
    j=g.mean(1,keepdims=True)-a
    i=g-a-h-j
    assert np.isclose(np.var(g),sum(np.var(x) for x in (a,h,j,i)))
    return np.array([np.var(x) for x in (a,h,j,i)])/np.var(g)
def effects(g):
    var={}
    for m in range(1,8):
        y=g
        axes=[]
        for k,letter in enumerate('MHJ'):
            if m & (1<<k):
                y=center(y,k); axes.append(letter)
            else:
                y=y.mean(k,keepdims=True)
        var[''.join(axes)]=np.var(y)/np.var(g)
    assert np.isclose(sum(var.values()),1.)
    return var
def switches(g):
    print('TM wins', (g>0).sum(),'positive D; original switches by quartet', switch(g.diagonal(axis1=1,axis2=2),0).sum())
    for tol in [0,.05,.1,.2]:
        for name, v in [('drive',g),('part',g.transpose(0,2,1))]:
            keep=switch(v,tol)
            pairs=sum(switch(v[:,:,[a,b]],tol).sum() for a,b in combinations(range(4),2))
            print(tol,name,keep.sum(),'/96 fixed; groups',keep.any(-1).sum(),'/24 pairs',pairs,'/576')
if __name__=='__main__':
    z=cube(exchange,'fine'); q=cube(exchange,'fast')
    print('diagonal')
    print('Fine TM',(z.diagonal(axis1=1,axis2=2)>0).sum(),'fast TM',(q.diagonal(axis1=1,axis2=2)>0).sum())
    print('flip count',((z*q)<0).sum(),'diag',((z*q).diagonal(axis1=1,axis2=2)<0).sum())
    for key in ('fine','fast','fine_norm','fast_norm'):
        g=cube(exchange,key)
        print('Exchange',key,'group, part, drive, inter',ratios(g))
        print('Composition of within-group variance',ratios(g)[1:]/(1.-ratios(g)[0]))
        scores=[]
        for panel in (14,15):
            v=cube(df[df.panel==panel],key)
            fx=effects(v)
            scores.append(fx)
            print(panel,{k:round(x,4) for k,x in fx.items()})
        if key in ('fine','fast'):
            switches(g)
            print(g[10])
            print('Mean gap',g.mean(),'SD',g.std())
            print('mean relative L2 in pp for te and tm', exchange[[key+'_te',key+'_tm']].mean())
            boot=np.random.default_rng(420).integers(0,24,(5000,24))
            a=g.mean((1,2),keepdims=True)
            h=g.mean(2,keepdims=True)-a
            j=g.mean(1,keepdims=True)-a
            i=g-a-h-j
            x=np.stack([np.mean(u*u,(1,2)) for u in (h,j,i)],axis=1)
            mix=x[boot].mean(1)
            mix/=mix.sum(axis=1,keepdims=True)
            print('bootstrap within shares H J I',np.percentile(mix,[2.5,97.5],axis=0))
            print('bootstrap within J-H',np.percentile(mix[:,1]-mix[:,0],[2.5,97.5]))
    from pathlib import Path
    if Path('factor21_height.csv').exists():
        d=pd.read_csv('factor21_height.csv').sort_values(['material','drive','height_index'])
        print(d.groupby('material').b.nunique().value_counts())
        for key in ['fine','fast','fine_norm','fast_norm']:
            z=cube(d,key)
            print('Height check',key,'Drive profile, b, interaction:',ratios(z)[1:]/(1.-ratios(z)[0]))
            for tol in [0,.1]:
                print(tol,'height and profile switches',switch(z,tol).sum(),switch(z.transpose(0,2,1),tol).sum())
            print(z[10])
        from factor21 import A, data, physical
        full = (d.groupby('material').b.nunique()==4).to_numpy()
        for key in ['fine','fast']:
            t=cube(d,key)[full]
            print(key,'4 distinct heights only, n=',len(t),'shares',ratios(t)[1:]/(1-ratios(t)[0]))
            u,v=[d[key+'_'+obs].values.reshape(24,4,4) for obs in ['te','tm']]
            x,y=[m.mean(1)-m.mean((1,2))[:,None] for m in (u,v)]
            print(key,'height variance split TE,TM,cross',np.array([np.sum(x*x),np.sum(y*y),-2*np.sum(x*y)])/np.sum((x-y)**2))
        d['err']=[abs(data(A,c,'tm')[0,b]/physical(c)[0,b]-1) for c,b in zip(d.material,d.b)]
        d['amp']=[abs(A['tm3'][c][b-1]) for c,b in zip(d.material,d.b)]
        d['diff']=[abs(data(A,c,'tm')[0,b]/data(A,c,'te')[0,b]-1) for c,b in zip(d.material,d.b)]
        by=d.groupby(['material','b'])[['fine_te','fine_tm','err','amp','diff','fine','fast']].mean()
        print('Spearman',len(by),by.corr('spearman')['fine_tm'])
    if Path('factor21_local.csv').exists():
        from factor21 import A, data, physical, norm
        t=pd.read_csv('factor21_local.csv')
        print('interventions',t.mean(),t.iloc[:,4:].lt(t.base,axis=0).sum())
        r=[]
        for c,b in zip(t.material,t.b):
            e=np.abs(data(A,c,'tm')[0]/physical(c)[0]-1)
            f=b+(-6 if b>=12 else 6)
            r.append((norm(e[b-1:b+2]),norm(e[f-1:f+2])))
        r=np.array(r)
        w=t[r[:,0]<=r[:,1]]
        print('3-layer relative profile error norm, RMS near & far',np.sqrt(np.mean(r*r,axis=0)))
        print('near profile error <= far, n',len(w),w.mean())
