from mxaxis import *
from collections import deque
@lru_cache(None)
def axis_weights(n,l):
    return np.load(d/f'ax{n}_{l}.npz')['w']
def features(pts,method):
    if method=='pair':
        from mxpair import pairfeat
        return pairfeat(pts)
    i,h,q,s,p=pts.T
    x=(i-11)/3;y=(h-31)/8
    # Added exploratory state variables; original poly and rf cases unchanged.
    if method=='logi':
        x=np.log(i/11.)/(3./11.);method='poly'
    if method in ('eta3','eta9'):
        n,l=(3,3) if method=='eta3' else (9,1)
        b=predict(pts,n,l,axis_weights(n,l))
        x=np.log(polar(np.exp(b[:,0,...,None]))[:,0]);method='poly'
    def row(v):
        z=(v-46)/5
        X=np.c_[np.ones_like(x),x,y,z,x*x,y*y,z*z,x*y,x*z,y*z]
        if method=='poly':Z=np.c_[x**3,y**3,z**3,x*y*z,x*z*z,y*z*z]
        elif method=='rf':
            R=np.random.default_rng(2).normal(size=(4,6))*.6
            Z=np.tanh(X[:,:4]@R)
        else:raise ValueError(method)
        return np.c_[X,Z]
    u=(row(q-s)+row(q+s))*.5
    return np.c_[u*(p==0)[:,None],u*(p==90)[:,None]]
def axis(pts,n,l,w,dims):
    z=predict(pts,n,l,w)
    return np.broadcast_to(z[...,None],(len(pts),)+dims).reshape(len(pts),-1)
def inference(pts,method,n,l,stay,w,R,weight,dims):
    if not np.all(np.isin(pts[:,4],(0,90))):raise ValueError('phi must be 0 or 90')
    x=np.linalg.solve(R.T,features(pts,method).T).T@weight
    if stay:x+=axis(pts,n,l,w,dims)
    return x.reshape(len(pts),*dims)
def compact(i):
    key=('one'if i=='1x1'else i)
    return key
def init(n,l,em):
    m0=em.mesh
    dims=(4,)+m0.shape
    if n:
        a=np.load(d/f'ax{n}_{l}.npz');w=a['w'];bk=axis(train,n,l,w,dims);price=float(a['cost'])
        return bk,price,w,dims
    u=m0.particle(np.ones(m0.shape),m.physics.nominal(m.physics.Pgas).D)
    nx=u/(u*m0.v).sum()*m0.vol
    z=np.ones_like(nx);base=np.log(np.stack((nx,z*2.2**2,z,z)))
    bk=np.repeat(base[None],len(train),axis=0)
    bk[:,0]+=2*np.log(train[:,0,None,None,None]/16.)
    return bk.reshape(len(train),-1),0.,np.empty(0),dims
def runfit(key):
    method,v,b=key.split('_');n,l=map(int,b.split('x'));stay=v=='keep'
    tic=time.process_time()
    em,step=rs.setup(G,0.,False)
    X,price,w,dims=init(n,l,em)
    P=features(train,method);Q,R=np.linalg.qr(P)
    assert np.linalg.matrix_rank(P)==P.shape[1]
    prj=Q.T@X;remain=X-Q@prj
    Xt=np.linalg.solve(R.T,features(tests,method).T).T
    lossx=np.sqrt(np.mean(remain**2))
    losst=np.sqrt(np.mean((axis(tests,n,l,w,dims)-Xt@prj)**2)) if n else np.nan
    state=prj.copy() if not stay else np.zeros_like(prj)
    sources=[ext(G,*row[1:]) for row in train]
    def residual(j,x):
        a,h,q,s,p=train[j];old=em._circuit;em.last=None;em._circuit=lambda _:sources[j]
        try:
            f,_=step(media,coil(h),a,'53',tol=2e-8,state=x.reshape(dims))
            assert em.failures==0
            return f.ravel()
        finally:em._circuit=old;em.last=None
    log=[];hist=deque(maxlen=7);point=[];flags={};path=models/key;path.mkdir(parents=True,exist_ok=True)
    loopprice=price+time.process_time()-tic
    print(key,'pre',loopprice,'axis',price,'rank',np.linalg.cond(R),'miss',lossx,losst,flush=True)
    start=state.copy();last=0
    for it in range(1,33):
        tic=time.process_time()
        x=Q@state
        if stay:x+=X
        F=np.stack([residual(j,u)for j,u in enumerate(x)])
        delta=Q.T@F
        y=state+delta
        hist.append((y,delta))
        if len(hist)>1:
            prev=list(hist)[:-1]
            L=np.stack([(f-delta).ravel()for _,f in prev])
            beta=np.linalg.lstsq(L@L.T,-L@delta.ravel(),rcond=1e-11)[0]
            y=y+sum(c*(yp-y)for c,(yp,_)in zip(beta,prev))
        inc=.79*(y-state)
        state+=inc/max(1.,abs(Q@inc).max()/1.2)
        loopprice+=time.process_time()-tic
        tic=time.process_time()
        pred=inference(tests,method,n,l,stay,w,R,state,dims)
        y=np.exp(pred[:,0]);value,mean=obs(y,tests)
        query=time.process_time()-tic;total=loopprice+query
        log.append([it,len(train)*it,price,loopprice,query,total,np.sqrt(np.mean(delta**2)),np.sqrt(np.mean(F**2)),lossx,losst])
        point.append(value)
        # All weights are kept temporarily. Choose by cost or prespecified epoch only.
        np.save(path/f'W{it}.npy',state)
        print(' '.join('%.6g'%q for q in log[-1]),flush=True)
        if it>=16 and (total>101 or log[-1][6]<1.e-8):break
    np.savez(path/'fit.npz',method=method,n=n,l=l,stay=stay,R=R,w=w,dims=dims,point=point,log=log,init=start)
def saved(key,it,pts):
    path=models/key;f=np.load(path/'fit.npz')
    return inference(pts,str(f['method']),int(f['n']),int(f['l']),bool(f['stay']),f['w'],f['R'],np.load(path/f'W{it}.npy'),tuple(f['dims']))
if __name__=='__main__':runfit(sys.argv[1])
