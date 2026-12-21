import numpy as np,pandas as pd
from scipy.stats import rankdata
from pathlib import Path
d=pd.read_csv('out21.csv')
m=pd.read_csv('pre21.csv').set_index('i')
def auc(sc,label):
    y=np.asarray(label);n=sum(y);r=rankdata(sc)
    return (r[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def ci(x):
    a=np.array(x).reshape(-1,4).mean(1);b=np.random.default_rng(901).choice(a,size=(10000,len(a))).mean(1)
    return np.round([a.mean(),*np.quantile(b,[.025,.975])],5)
def stat(x):
    u=d.query('drive=="h" and i in @x.index')
    e=u.pivot(index='i',columns=['k','n'],values='err')*100
    print('N',len(x),'n8 chosen',sum(x.grid==8))
    print(e.agg(['mean','median',lambda t:t.quantile(.9),'max']).T.round(4))
    for n in [24,10]:
        w=e.xs(n,level=1,axis=1)
        yes=w.te<w.tm;pred=x.rankobs=='te'
        print(n,sum(yes),'wins TE; TP FP FN TN',sum(yes&pred),sum(~yes&pred),sum(yes&~pred),sum(~yes&~pred))
        print('auc:', {k:round(auc(z,yes),3) for k,z in {'score':x.score,'at':x['at'],'q':x.q,'global':x.unweighted,'-rho':-x.rho,'-b':-x.b}.items()})
        print('TM only; rule if both archived; best-of-two',w.tm.mean(),w.te.where(pred,w.tm).mean(),np.minimum(w.tm,w.te).mean())
        key=x.groupby('group').score.mean().nlargest(len(x)//16).index;sel=x.group.isin(key)
        print('extra TE group top quarter vs random',w.both.where(sel,w.tm).mean(),(w.tm*.75+w.both*.25).mean(),w.both4.where(sel,w.tm4).mean(),(w.tm4*.75+w.both4*.25).mean())
        for k in ['tm','both','both4','std4','prior']:
            print(n,'tm4 -',k,ci(w.tm4-w[k]),'wins',sum(w.tm4<w[k]))
    a=e['adapt',0]
    for n in (8,10,12,14):print('adapt -',n,ci(a-e['tm4',n]))
    print('gain spearman',x.rho.corr(e['tm4',8]-e['tm4',12],method='spearman'))
    frac=(x.grid==8).mean()
    print('matched random',ci(a-frac*e['tm4',8]-(1-frac)*e['tm4',12]))
    print('V4 vs B4 10',ci(e['V4',10]-e['tm4',10]))
if __name__=='__main__':
    for x in (m[:96],m[96:],m):stat(x)
    print((100*d[d.n==24].groupby(['k','drive']).err.mean().unstack()).round(4))
    print('res',d.res.max(),'balance',d.balance.max())
    if Path('bench21.csv').exists():
        t=pd.read_csv('bench21.csv')
        print(t.groupby(['obs','n']).ms.agg(['mean','median',lambda z:z.quantile(.9)]))
