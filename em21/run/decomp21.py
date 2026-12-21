"""Matched diagnostics. No scoring code used by prospective predictions."""
from design import *
from make import physical
from solve import checks
def analyze(i):
    c=context(i);inp=inputs(i);J,b,L=inp; F=spatial.current(N,J,b)
    w=physical(c)
    def exact(x):
        S=inflate(L,x)
        E,_=spatial.solve_sigma(F,S,tol=1e-9)
        res=checks(N,J,b,E,S)
        assert res['res']<1.2e-9
        return E,S,res
    E,S,_=exact(w)
    y=power(E,S);scale=norm(y); z=y-power(E[:2],S[:2])
    out=[]
    for obs in ['te','tm','both','teZ','tmZ','teH','tmH','true','tmNative','teNative']:
        if obs=='true': x=w
        elif obs.endswith('Native'): x=profile(A[obs[:2]][c],obs=='tmNative')
        else:
            x=data(A,c,obs[:2] if obs!='both' else obs)
            if obs.endswith('Z'):x[3:]=w[3:]
            if obs.endswith('H'):x[:3]=w[:3]
        T,D,r=exact(x) if obs!='true' else (E,S,{'res':0})
        q=power(T,D);h=power(*field(inp,x,fast))
        a=(q-y)/scale;d=(h-q)/scale;g=(h-y)/scale
        horizontal=(power(T[:2],D[:2])-power(E[:2],S[:2]))/scale
        vert=a-horizontal
        out.append(dict(i=i,c=c,obs=obs,res=r['res'],ref=norm(a),num=norm(d),fast=norm(g),cross=2*np.vdot(a,d),
           Ez=norm(E[2]-T[2])/norm(E[2]),H=norm(horizontal),Z=norm(vert),HZ=2*np.vdot(horizontal,vert),
           total=abs(q.sum()/y.sum()-1),peak=abs(q.max()/y.max()-1),height=b,
           hrel=norm(x[:3,1:]-w[:3,1:])/norm(w[:3,1:]),srel=norm(x[3:]-w[3:])/norm(w[3:])))
    return out
if __name__=='__main__':
    with Pool(3) as p: d=pd.DataFrame(sum(p.map(analyze,cases),[]))
    d.to_csv('diagnosis21.csv',index=False)
    old=pd.read_csv('results.csv')
    old=old.query('k=="B" and n==10 and pre==1 and post==7 and m==3 and tol==.01 and obs in ["te","tm","both","true"]')
    vv=d.merge(old,on=['i','obs']);assert len(vv)==384
    print('diff old',abs(vv.fast-vv.P).max())
    assert abs(vv.fast-vv.P).max()<1.e-8
    print(d.groupby('obs')[['ref','num','fast','H','Z','Ez']].mean()*100)
