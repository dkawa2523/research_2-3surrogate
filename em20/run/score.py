from design import *
from make import physical
from solve import checks
def gap(x,y):
    return norm(x-y)/(norm(x)+norm(y))
def rr(x,y):
    return norm(x-y)/norm(y)
def one(i):
    inp=inputs(i);c=context(i)
    J,b,L=inp
    w=physical(c);wt=reverse(w);wz=w.copy();wz[3:]=wt[3:]
    def ref(w):
        S=inflate(L,w)
        E,its=spatial.solve_sigma(spatial.current(N,J,b),S,tol=1e-9)
        r=checks(N,J,b,E,S)['res'];assert r<1.1e-9
        return E,power(E,S),r
    E,Y,r=ref(w);W,Z,r2=ref(wt);U,V,r3=ref(wz)
    rows=[];hs={}
    for o,t in list(proposals())+[('true',fast),('true_avg',fast)]:
        p=w if o=='true' else (np.repeat(means(w)[:,None],N,axis=1) if o=='true_avg' else data(A,c,o))
        X,S=field(inp,p,t);H=power(X,S)
        if not o.startswith('true'):assert stamp(H)==pre[(i,o,*t)]
        if t==fast:hs[o]=H
        rows.append([i,o,*t,rr(H,Y),rr(X,E),rr(X[2],E[2]),abs(H.sum()/Y.sum()-1),
                     abs(H.max()/Y.max()-1),rr(H,Z),rr(H,V)])
    f=hs['both'];z=hs['reverse']
    # Independent target orientation, calibrated orientation held fixed.
    labels=[Y,Z]; center=(Y/norm(Y)**2+Z/norm(Z)**2)/(1/norm(Y)**2+1/norm(Z)**2)
    risk=lambda x:np.sqrt(sum(rr(x,q)**2 for q in labels)/2)
    noise=hs['both']-hs['true'];numer=hs['true']-Y
    N2=norm(Y)**2
    return rows,[i,c,max(r,r2,r3),gap(E[2],W[2]),gap(Y,Z),gap(E[2],U[2]),gap(Y,V),
        risk(center),risk(f),risk((f+z)*.5),risk(hs['avg']),rr(z,Z),rr(f,Y),
        norm(noise)**2/N2,norm(numer)**2/N2,2*np.vdot(noise,numer).real/N2,
        norm(hs['both']-Y)**2/N2]
if __name__=='__main__':
    check('pre.sha')
    pre=pd.read_csv('pre.csv').set_index(keys).sig.to_dict()
    with Pool(4) as pool:out=pool.map(one,cases)
    df=pd.DataFrame(sum([v[0] for v in out],[]),columns=keys+'P E Ez total peak rev rz'.split())
    df.to_csv('results.csv',index=False)
    ag=pd.DataFrame([v[1] for v in out],columns='i c residual Ezflex Pflex Ezax Pax riskfloor riskuse riskmix riskavg rightrev right id2 num2 cross all2'.split())
    assert np.max(abs(ag.id2+ag.num2+ag.cross-ag.all2))<1e-12
    ag.to_csv('pairs.csv',index=False)
    print(len(df),df.groupby('obs').P.mean()*100,ag.mean())
