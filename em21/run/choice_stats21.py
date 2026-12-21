import numpy as np,pandas as pd
from pathlib import Path
routes=pd.read_csv('route21.csv',index_col='c')
d=pd.read_csv('choice_out21.csv')
e=100*d[d.noise==0].pivot(index='i',columns=['k','n'],values='err')
def gmean(x):return np.array(x).reshape(-1,4).mean(1)
def diff(x):
    # Bootstrap the realized paired group differences with assignments held fixed.
    a=gmean(x);r=np.random.default_rng(43318)
    return np.round([a.mean(),*np.quantile(r.choice(a,(10000,len(a))).mean(1),[.025,.975])],5)
if __name__=='__main__':
    c=pd.read_csv('choice_time21.csv')
    t=c.groupby(['k','n','i']).ms.median().groupby(['k','n']).mean()
    print('timing',t)
    ttm=t['tm2d',0]/4;tte=t['te2d',0]/4
    print('time single, both',ttm,tte)
    print('noise first design each')
    print(100*d[d.i%4==0].groupby(['k','n','noise']).err.mean().unstack())
    for a,b in [('tm4','both4'),('std','std2')]:
        T=e[a,12];B=e[b,10];C=e[b,12]
        r=T*.75+B*.25
        print('policy',a,b)
        print('fixed T,B,C,random,oracle',T.mean(),B.mean(),C.mean(),r.mean(),np.minimum(gmean(T),gmean(B)).mean())
        print('cost fixed',t[a,12]+ttm,t[b,10]+ttm+tte,t[b,12]+ttm+tte)
        order=pd.read_csv('choice_pre21.csv').query('noise==0').groupby('c').score.mean()
        print('rank correlation',order.corr(pd.Series(gmean(T-B)),method='spearman'))
        for s in routes:
            w=np.repeat(routes[s].to_numpy(),4)
            y=B.where(w,T)
            print(s,round(y.mean(),6),'vs rand',diff(y-r),'vs T',diff(y-T),'wins',sum(gmean(T-B)[routes[s]]>0))
        print('time rand, q/rho, simple',base:=ttm+.25*(t[b,10]+tte)+.75*t[a,12],base+t['score',0],base+t['simple',0]/4)
        for n in (10,12):
            w=np.repeat(routes.score.to_numpy(),4)
            print('fix n, extra TE targeted',n,diff(e[b,n].where(w,e['tm4',n])))
    for h in (10,12):
        print('tm4 n',h,'vs both',diff(e['tm4',h]-e['both4',h]))
