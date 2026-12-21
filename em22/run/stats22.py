import pandas as pd,numpy as np
from pathlib import Path
p=pd.read_csv('err22.csv');p['err']*=100;p['total']*=100;p['peak']*=100
times=pd.read_csv('clock22.csv')
idx=['i','k','base','m','obs']
tm=times.groupby(idx).ms.median().reset_index()
a=p.merge(tm,on=idx)
a['code']=a.k+'_'+a.base+'_'+a.m.astype(str)
def ci(x):
    y=np.asarray(x).reshape(-1,4).mean(1);s=np.random.default_rng(4272).choice(y,size=(20000,len(y))).mean(1)
    return np.round([y.mean(),*np.quantile(s,[.025,.975])],5)
def stats(x):
    return x.groupby('code').agg(P=('err','mean'),medP=('err','median'),p90=('err',lambda z:z.quantile(.9)),clock=('ms','mean'),p90ms=('ms',lambda z:z.quantile(.9)),peak=('peak','mean'),total=('total','mean')).sort_values('clock')
def budgets(y):
    print('time budget, best J2, E and reference current')
    for budget in [4,5,6,8,10]+[y.loc[f'E_flat_{s}','clock'] for s in [4,6,8,10]]:
        print(round(budget,4),end=' ')
        for k in ['J2','E','J3','Jlift']:
            t=y[y.index.str.startswith(k)&(y.clock<=budget)]
            best=t.P.idxmin() if len(t) else 'na'
            print(best,round(t.P.min(),4),end='; ')
        print()
def performance():
    s=stats(a)
    s.to_csv('performance22.csv')
    print(s.loc[[f'{k}_{m}' for m in [4,6,7,8,10,14] for k in ['J2_harm','E_flat','J3_harm']]].round(4).to_string())
    for e in [a,a[a.i<4064],a[a.i>=4064]]:budgets(stats(e))
    r=p.pivot(index='i',columns=['k','base','m','obs'],values='err')
    for m in [4,6,7,8,10]:
        print('equivalent full-rule max diff',m,abs(r['Jlift','harm',m,'both']-r['J3','harm',m,'both']).max())
    for km in [6,7,8,9,10]:
        for key in [('E','flat',km-1,'both'),('J3','harm',km,'both')]:
            b=r['J2','harm',km,'both']-r[key]
            print('J2',km,'minus',key,ci(b),sum(b<0))
    print('diagnostics')
    print(p.query('k=="ref" or (k=="J2" and base=="harm" and m==8)').groupby(['k','obs'])[['err','total','peak']].mean())
    print(p.query('obs=="oracle"').groupby(['k','m']).err.mean().unstack().round(5))
    print(pd.read_csv('case22.csv').mean())
if __name__=='__main__':performance()
