from lab import *
from features9 import *
from collections import deque
from pathlib import Path
dest=Path('../weights')
def fit(key,r,iters=17):
    tic=clock();begin()
    data=np.load(d/'design.npz');pts=data['t'];C=data['C']
    em,step=rs.setup(G,0.,False);mesh=em.mesh;dims=(4,)+mesh.shape
    assert N==np.prod(dims)
    prices=0.;coef=np.empty((0,0))
    if key not in ('direct','classic','rf'):
        f=np.load(d/'nine.npz');prices=float(f['cpu']);coef=bcoef(f['pts'],f['X'])
    u,b=state(pts,key,coef)
    if b is not None:
        X=np.broadcast_to(b[...,None],(len(pts),)+dims).reshape(len(pts),-1)
    else:
        # same analytic density scale as earlier direct baseline
        a=mesh.particle(np.ones(mesh.shape),ph.nominal(3.).D)
        n=a/(a*mesh.v).sum()*mesh.vol
        one=np.ones_like(n)
        x0=np.log(np.stack([n,one*2.2**2,one,one]))
        X=np.repeat(x0[None],len(pts),axis=0)
        X[:,0]+=2*np.log(pts[:,0,None,None,None]/16.)
        X=X.reshape(len(pts),-1)
    P=basis(u,r);V,R=np.linalg.qr(C@P)
    assert np.linalg.matrix_rank(R)==r
    Q=np.linalg.solve(R.T,P.T).T;proj=V.T@C
    sources=[ext(G,h,D,S,0)for i,h,p,a,D,S in pts]
    keep=key not in ('direct','classic','rf','init','nonly','splice','plain')
    W=proj@X
    if keep:W*=0
    cost=clock()-tic+prices
    print('begin',key,r,'cost',cost,'cond',np.linalg.cond(R),flush=True)
    hist=deque(maxlen=7);outs=[];records=[]
    buf=dest/(key+str(r));buf.mkdir(exist_ok=True)
    np.savez(buf/'base.npz',R=R,coef=coef if keep or key in ('nonly','splice') else np.empty((0,0)),cost=cost)
    for it in range(1,iters+1):
        tic=clock()
        x=Q@W
        if keep:x+=X
        F=np.empty_like(x)
        old=em._circuit
        for j,(i,h,p,a,D,S) in enumerate(pts):
            update(p,a,step)
            em._circuit=lambda _:sources[j];em.last=None
            f,_=step(media,coil(h),i,'53',tol=2e-8,state=x[j].reshape(dims))
            assert em.failures==0
            F[j]=f.ravel()
        em._circuit=old;em.last=None
        delta=proj@F
        y=W+delta
        if hist:
            L=np.stack([(f-delta).ravel()for _,f in hist])
            beta=np.linalg.lstsq(L@L.T,-L@delta.ravel(),rcond=1e-11)[0]
            tmp=y.copy()
            for c,(yp,_) in zip(beta,hist):tmp+=c*(yp-y)
        else:tmp=y
        hist.append((y,delta))
        inc=.79*(tmp-W);W+=inc/max(1.,abs(Q@inc).max()/1.2)
        cost+=clock()-tic
        tic=clock()
        pred=infer(queries,key if key!='init' else 'direct',r,coef,R,W)
        q=clock()-tic
        rec=[it,50*it,prices,cost,q,cost+q,np.sqrt(np.mean(delta**2)),np.sqrt(np.mean(F**2))]
        print(' '.join('%.7g'%x for x in rec),flush=True)
        records.append(rec);outs.append(pred)
        np.savez(buf/'out.npz',records=records,pred=outs)
        if it>=4:np.save(buf/f'w{it}.npy',W)
    (buf/'done').touch()
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 17)
