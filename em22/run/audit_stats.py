import pandas as pd,numpy as np
keys='i k base m obs'.split()
def read(clock,score):
    times=pd.read_csv(clock).groupby(keys).ms.median()
    d=pd.read_csv(score).set_index(keys).join(times,how='inner').reset_index()
    d['err']*=100
    d['name']=d.k+'_'+d.base+'_'+d.m.astype(str)
    return d
def frontier(s,name,budget):
    b=s.loc[s.index.str.startswith(name)]
    best=(np.inf,'none')
    for i,(t,x) in b.iterrows():
        if t>budget:continue
        best=min(best,(x,i))
        for j,(v,y) in b.iterrows():
            if v>budget:
                a=(budget-t)/(v-t)
                best=min(best,((1-a)*x+a*y,f'{i} to {j}, {a:.3f}'))
    return best
def ci(v):
    x=np.asarray(v).reshape(-1,4).mean(1)
    b=np.random.default_rng(32759).choice(x,(20000,len(x))).mean(1)
    return np.round([x.mean(),*np.quantile(b,[.025,.975])],6)
def report(d):
    a=d.groupby('name')[['ms','err']].mean().sort_values('ms')
    print(a.round(5))
    r=d.pivot(index='i',columns='name',values=['ms','err'])
    for x,y in [('J2+_harm_7','E_harm_6'),('J2_harm_9','E_harm_7'),('J2_harm_7','J3_harm_7'),('J2_harm_7','E_flat_6')]:
        print(x,'minus',y,*(ci(r[z,x]-r[z,y]) for z in ['ms','err']),int((r['err',x]<r['err',y]).sum()))
    for t in [4.,5.,6.]:
        for k in ['J2','E','J3']:
            z=a.loc[a.index.str.startswith(k)&(a.ms<=t)].sort_values('err')
            print(t,k,('none' if z.empty else (z.index[0],round(z.err.iloc[0],5))),frontier(a,k,t))
if __name__=='__main__':
    report(read('clock22.csv','err22.csv'))
    report(read('audit_clock.csv','audit_score.csv'))
