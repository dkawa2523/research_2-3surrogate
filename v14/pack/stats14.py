from fit14 import *
from budget14 import interval
def stats():
    a=pd.read_csv('data/robust.csv')
    x=[]
    for t,g in a.groupby('task'):
        means={k:h.sort_values(['seed','b','type']).error.values.reshape(20,-1) for k,h in g.groupby('method')}
        for k,ar in means.items():
            for comp,z in means.items():
                if k==comp:continue
                x.append([t,k,comp,100*np.median(ar),100*np.median(z),100*np.quantile(ar,.9),100*np.max(ar),*interval(ar,z),np.mean(ar<z)])
    a=pd.DataFrame(x,columns='task method base error baseline p90 worst gain lo hi frac'.split())
    print(a.query('method=="integralNN"').round(6).to_string(index=False));a.to_csv('data/robust_stats.csv',index=False)
def timing():
    X=[(source(key,t),t) for key in keysother() for t in ['FE1','hidden']]
    S=weights(cfg,None);f=source_fields()[0]
    times=[];rng=np.random.default_rng(14391)
    for i in range(-10,240):
        Y,t=X[i%40];b=bl[i%3]
        for label in rng.permutation(['old7','v13','native1','native7','integralNN','clip']):
            a=ns()
            code0=whole(Y) if label=='clip' else tempfit(Y) if label=='integralNN' else code(Y,label)
            a1=ns();op=analytic(code0,b) if label in ['clip','integralNN'] else dec14(code0,b,label)
            a2=ns();val=evaluate(op,f,S);a3=ns()
            if i>=0:times.append([i,t,label,*[dt/1000 for dt in [a1-a,a2-a1,a3-a2,a3-a1,a3-a]]])
    d=pd.DataFrame(times,columns='rep task method save prep warm prediction total'.split())
    d.to_csv('data/robust_timing.csv',index=False)
    print(d.groupby('method')[['save','prep','warm','prediction','total']].median().round(2))
if __name__=='__main__':stats();timing()
