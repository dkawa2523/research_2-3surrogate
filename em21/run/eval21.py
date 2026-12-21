from study21 import *
from make import physical
from solve import checks
def exact(F,x,L):
    S=inflate(L,x)
    T,_=spatial.solve_sigma(F,S,tol=1e-9)
    r=checks(N,F,None,T,S)
    assert r['res']<1.15e-9
    return power(T,S),r
def one(i):
    inp=layouts(i);J,b,L=inp; F=spatial.current(N,J,b);c=group(i)
    rec={k:a[c] for k,a in inputs21.items()}
    row=pre.loc[i]; fields={}
    for k,n in compare:
        y=run(inp,rec,k,n)
        assert stamp(y)==row[k+str(n)]
        fields[k,n]=y
    out=[];w=physical(200+c)
    for name,a in [('h',0),('iq',.25j),('eq',1)]:
        if a and i%4:continue
        G=F+a*F[[2,1,0]].swapaxes(1,3)
        ref,r0=exact(G,w,L)
        def score(k,n,p,r=0.,bal=0.):
            out.append(dict(i=i,c=c,family=int(i>=896),drive=name,k=k,n=n,
                err=norm(p-ref)/norm(ref),total=abs(p.sum()/ref.sum()-1),
                peak=abs(p.max()/ref.max()-1),prof=norm((p-ref).sum((0,1)))/norm(ref.sum((0,1))),
                res=max(r,r0['res']),balance=max(bal,r0['balance'])))
        for k in arms:
            p,r=exact(G,get(rec,k),L);score(k,24,p,r['res'],r['balance'])
        if not a:
            for (k,n),p in fields.items():score(k,n,p)
    return out
if __name__=='__main__':
    check('pre21.sha')
    pre=pd.read_csv('pre21.csv').set_index('i')
    inputs21=dict(np.load('inputs21.npz'))
    with Pool(6) as pp: d=pd.DataFrame(sum(pp.map(one,ids,chunksize=2),[]))
    d.to_csv('out21.csv',index=False)
    print(d.res.max(),d.balance.max(),len(d))
    print((d.query('drive=="h"').groupby(['k','n','family']).err.mean().unstack()*100).round(4))
    print((d.query('n==24').groupby(['k','drive']).err.mean().unstack()*100).round(4))
