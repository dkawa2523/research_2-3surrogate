from design import *
df=pd.read_csv('results.csv');T=pd.read_csv('timing.csv')
g=keys[2:]
s=df[df.obs=='both']
def group():
    h=s.groupby(g)[['P','Ez','E','total','peak']].mean()*100
    h['p90']=100*s.groupby(g).P.quantile(.90)
    h['ms']=T.groupby(g).ms.median()
    h['mean']=T.groupby(g).ms.mean()
    h['t90']=T.groupby(g).ms.quantile(.9)
    return h
G=group()
def best(b,W=G):
    return W[W.ms<=b].sort_values('P').groupby('k').head(1)
def losses(t,val='P'):
    return s.set_index(g).loc[t].sort_values('i')[val].values
def compare(a,b):
    x=losses(a);y=losses(b);u=100*(y-x)
    v=u.reshape(-1,4).mean(1)
    interval=np.quantile(np.random.default_rng(5241).choice(v,(20000,24)).mean(1),[.025,.975])
    return [np.mean(u),sum(u>0),sum(v>0),*interval]
if __name__=='__main__':
    G.to_csv('methods.csv')
    print(G.reset_index().query('n==10 and tol==.01').round(4).to_string(index=False))
    for b in [3.,4.]:print(best(b).round(4).to_string())
    print('obs')
    print((df[(df.k=='B')&(df.n==10)&(df.pre==1)&(df.m==3)].groupby('obs')[['P','Ez','E','total','peak']].mean()*100).round(4))
    print('matched')
    for t in [primary,fast]:
        for k in ['M','X','V','F','D']:
            pre=int(k in ('F','V'))
            print(t[4],k,np.round(compare(t,(k,10,pre,8-pre,t[4],.01)),3))
