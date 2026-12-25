from learn import avg,teacher,diffusion,deque,get_context,time,S,sys
from angular import *
arms=['physics','mean','initFull','template','NT','HR','swap']
seeds=[87,242,601]
def prepare():
    with bank() as d:
        X=d['x'];z=avg(np.exp(X/S))
        for arm in ('NT','HR'):
            np.savez(ROOT/'labels'/f'{arm}.npz',avg=z,initial=X[:,0:2] if arm=='NT' else X[:,2:])
        u=X.copy();u[:,2:]=X[[2,1,0,4,3,6,5,8,7],2:]
        u+=S*np.log(z/avg(np.exp(u/S)))
        np.savez(ROOT/'labels/swap.npz',avg=z,initial=u)
def data(arm):
    if arm=='physics':return {}
    with np.load(ROOT/'labels'/f'{arm}.npz') as f:return dict(f)
def initial(arm,obs,force,prior):
    z=force(prior)
    if arm in ['initFull','swap']:z[:]=obs['initial']
    if arm=='NT':z[:,:2]=obs['initial']
    if arm=='HR':z[:,2:]=obs['initial']
    if arm!='physics':np.testing.assert_allclose(avg(np.exp(z/S)),obs['avg'],rtol=1e-11)
    return z
def fit(job):
    arm,seed,steps=job
    tick=time.process_time()
    lab=engine();em,F=lab.rs.setup('M',0.,False);m=em.mesh
    A=design(seed);walls=[wall(z,m) for z in A]
    L,B,cond=matrices(A);idx=np.cumsum(list(map(len,[b.T for b in B])))[:-1]
    Y=fourier(m);obs=data(arm);force=teacher(obs,arm,m,lab)
    d0=obs['center'] if arm=='template' else diffusion(m,lab)
    prior=np.broadcast_to(d0,(9,*d0.shape)).copy()
    prior[:,0]+=2*np.log(amp(coords())/11.5)[:,None,None]
    base=initial(arm,obs,force,prior)
    H=columns(coords())[0]@L[0];pinv=np.linalg.pinv(H)
    def lock(V):
        if arm in ('physics','start'):return V
        c=V[:idx[0]];z=H@c
        c+=pinv@(force(z.reshape(9,4,12,18)).reshape(9,-1)-z)
        return V
    C=np.zeros((sum(x.shape[1] for x in B),864))
    C[:idx[0]]=B[0].T@columns(A)[0][:,:9]@np.linalg.solve(columns(coords())[0][:,:9],base.reshape(9,-1))
    def encode(V):return eval_on(np.split(V,idx),B,Y)
    def evaluate(x,a,w):
        lab.update(3.,w,F);em.last=None
        z,out=F(lab.media,coil(lab,a),amp(a),'53',tol=2e-10,state=x)
        assert not em.failures and np.isfinite(z).all()
        return z,out[2]/amp(a)**2
    past=deque(maxlen=5);logs=[];save={}
    prep=time.process_time()-tick
    charge=0. if arm=='physics' else float(np.loadtxt(ROOT/'bank_seconds.txt'))
    for j in range(1,steps+1):
        begin=time.process_time()
        X=encode(C)
        R,P=map(np.stack,zip(*(evaluate(x,a,w) for x,a,w in zip(X,A,walls))))
        D=np.vstack(project(R,B,Y))
        target=lock(C+D);D=target-C
        update=target.copy()
        if past:
            Z=np.stack([(v-D).ravel() for _,v in past])
            alpha=np.linalg.lstsq(Z@Z.T,-Z@D.ravel(),rcond=1e-11)[0]
            for t,(old,_) in zip(alpha,past):update+=t*(old-target)
        past.append((target,D))
        delta=.79*(update-C)
        C=lock(C+delta/max(1.,abs(encode(delta)).max()/1.2))
        # RF power is read from the already-evaluated physics, never from 3D labels.
        pc=project(P,B,Y)
        model=np.vstack([v@np.c_[a,b] for v,a,b in zip(L,np.split(C,idx),pc)])
        save[f'c{j}']=model
        r0=np.sqrt(np.mean(R**2,axis=(0,2,3,4)))
        spatial=R-R.mean(-1,keepdims=True)
        prep+=time.process_time()-begin
        logs.append([j,j*len(A),prep+charge,prep,abs(R).max(),np.mean(R**2)**.5,np.mean(spatial**2)**.5,*r0])
        print(arm,seed,j,round(prep+charge,3),np.round(logs[-1][5:7],7),flush=True)
        if j>=12:break
    path=ROOT/'models'/f'{arm}_{seed}.npz'
    tmp=path.with_suffix('.incomplete.npz')
    np.savez(tmp,logs=logs,A=A,cond=cond,**save)
    tmp.replace(path)
def batch(tasks,n):
    (ROOT/'models').mkdir(exist_ok=True)
    with get_context('fork').Pool(n,maxtasksperchild=1) as pool:
        pool.map(fit,tasks,chunksize=1)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:
        tasks=[(a,s,12) for s in seeds for a in arms if not (ROOT/'models'/f'{a}_{s}.npz').exists()]
        if tasks:batch(tasks,int(sys.argv[1]))
