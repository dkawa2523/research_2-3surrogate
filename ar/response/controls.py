"""Matched post hoc mechanism controls. Only use solver residuals during estimation."""
from tailfit import *
def columns(kind,ix):
    if kind=='free':return [l+i for l,i in zip(low,ix)]
    if kind=='fixed':return [sorted(h,key=lambda t:(-max(t.count(j) for j in set(t)),len(t),t))[:12] for h in high]
    raise KeyError(kind)
def train(kind):
    F,m=setup();tic=time.process_time()
    A=design(151);Y=modes(m);X0=taylor(A,3);X=X0.copy()
    n0,tc=np.load(ROOT/'models/T1.npz')['stats'][-1][1:]
    hist=deque(maxlen=5);rows=[]
    for j in range(1,7):
        R=project(F,X,A,Y)
        if j==1:
            ix=columns(kind,birth(A,Y,X,R,'state') if kind=='free' else [])
            B=phi(A,ix);L=[np.linalg.pinv(b) for b in B]
            cuts=np.cumsum(list(map(len,ix)))[:-1]
            C=np.zeros((sum(map(len,ix)),864))
        inc=np.vstack([v@R[:,k] for k,v in enumerate(L)])
        P=C+inc;W=P.copy()
        if hist:
            D=np.stack([(r-inc).ravel() for _,r in hist])
            q=np.linalg.lstsq(D@D.T,-D@inc.ravel(),rcond=1.e-11)[0]
            for z,(p,r) in zip(q,hist):W+=z*(p-P)
        hist.append((P,inc))
        C=C+.79*(W-C)
        X=X0+vec(np.split(C,cuts),B,Y)
        rows.append([j,n0+88*j,tc+time.process_time()-tic,np.mean(R**2)**.5,abs(X-X0).max()])
        print(kind,np.round(rows[-1],7),flush=True)
    import json
    np.savez(ROOT/f'models/control_{kind}.npz',terms=json.dumps(ix),stats=rows,C=C)
if __name__=='__main__':
    with get_context('fork').Pool(2,maxtasksperchild=1) as p:p.map(train,['free','fixed'])
