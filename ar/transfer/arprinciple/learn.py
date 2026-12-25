"""Fit a single operator over all seven inputs by projection of the coupled updates."""
from domain import *
from collections import deque
from multiprocessing import get_context
import sys,time
S=np.array([1,2,1,1])[:,None,None]
WEIGHT=np.arange(18)+.5
def avg(V):
    return (V@WEIGHT).mean(-1)[...,None,None]/WEIGHT.sum()
def columns(x):
    x=np.atleast_2d(x)
    b=x[:,:4];a=x[:,4:];i=b[:,:1]
    def products(z,n):
        ix=np.array(list(comb(range(z.shape[1]),n)))
        return z[:,ix].prod(-1)
    def cross(v,w):return (v[:,:,None]*w[:,None,:]).reshape(len(x),-1)
    bb=products(b,2);aa=products(a,2);aaa=products(a,3)
    # Nonconstant azimuthal modes vanish strictly for d=s=v=0.
    return [np.c_[np.ones(len(x)),b,b*b,bb[:,[1,2,3,5,6,8]],aa,i*i*b,i*aa],
            np.c_[a,cross(a,b),cross(a,i*b),aaa],np.c_[aa,i*aa],aaa]
def fourier(m):
    return np.cos(np.arange(4)[:,None]*m.t)*np.array([1.,2**.5,2**.5,2**.5])[:,None]
def matrices(A):
    L=[];B=[];Q=[]
    for z in columns(A):
        q,r=np.linalg.qr(z,mode='reduced')
        L.append(np.linalg.inv(r));B.append(q);Q.append(np.linalg.cond(z))
    return L,B,Q
def eval_on(coeff,B,Y):
    return (np.stack([b@c for b,c in zip(B,coeff)],axis=-1)@Y).reshape(len(B[0]),-1,12,18,32)
def project(samples,B,Y):
    z=samples.reshape(len(samples),-1,32)@Y.T/32
    return [b.T@z[...,j] for j,b in enumerate(B)]
def predict(model,A):
    B=columns(A)
    ps=np.cumsum([len(u.T) for u in B])[:-1]
    z=eval_on(np.split(model,ps),B,fourier(grid()))
    P=z[:,4]*amp(A)[:,None,None,None]**2
    return np.stack([np.exp(z[:,0]),np.exp(z[:,1]/2),P,np.exp(z[:,2])+np.exp(z[:,3])],axis=1)
def diffusion(m,lab):
    d=m.particle(np.ones(m.shape),lab.ph.nominal(3.).D)
    n=(d/(d*m.v).sum()*m.vol*(11.5/16)**2)[...,0]
    return np.log(np.stack([n,np.full_like(n,2.2**2),np.ones_like(n),np.ones_like(n)]))
def data(arm):
    if arm=='physics':return {}
    with np.load(ROOT/'labels'/f'{arm}.npz') as f:return dict(f)
def prepare():
    (ROOT/'labels').mkdir(exist_ok=True)
    with bank() as d:
        X=d['x'];means=avg(np.exp(X/S))
        def store(name,**extra):np.savez(ROOT/'labels'/f'{name}.npz',avg=means,**extra)
        store('mean')
        store('initFull',initial=X)
        store('template',center=X[1])
        store('n',n=X[:,0])
        store('T',T=X[:,1])
        store('nT',n=X[:,0],T=X[:,1])
        store('full',n=X[:,0],T=X[:,1],h=X[:,2],r=X[:,3])
        store('start',n=X[:,0],T=X[:,1])
        mask=d['area']>0
        store('wall',mask=mask,flux=d['flux'][:,mask]/d['area'][mask])
        np.savetxt(ROOT/'bank_seconds.txt',[d['cpu']])
def teacher(y,arm,m,lab):
    if arm=='physics':return lambda x:x
    if arm=='wall':
        mask=y['mask']
        w=np.array([wall(x,m)[...,0] for x in coords()])[:,mask]
        bnd=np.zeros((12,18));bnd[mask]=1
    def force(X):
        V=np.exp(X/S)
        target=X+S*np.log(y['avg']/avg(V))
        for j,name in enumerate(['n','T','h','r']):
            if name in y:target[:,j]=y[name]
        if arm=='wall':
            t=np.exp(.5*target[:,1,mask])
            D=lab.ph.nominal(3.).D*(t+k*330/e)/(2.5+k*330/e)
            nb=y['flux']*(1/(w*np.sqrt(e*t/(39.948*u)))+.5*m.dr/D)
            n=np.exp(target[:,0]);n[:,mask]=nb
            wbar=avg(n*bnd)
            factor=(y['avg'][:,0]-wbar)/avg(n*(1-bnd))
            assert factor.min()>0
            target[:,0]=np.log(n*np.where(bnd,1,factor))
        return target
    return force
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
    base=force(prior)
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
        if j>=12 and prep+charge>60.:break
    np.savez(ROOT/'models'/f'{arm}_{seed}.npz',logs=logs,A=A,cond=cond,**save)
def batch(tasks,n):
    (ROOT/'models').mkdir(exist_ok=True)
    with get_context('fork').Pool(n,maxtasksperchild=1) as pool:
        pool.map(fit,tasks,chunksize=1)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:batch([(key,int(seed),24) for seed in sys.argv[2].split(',') for key in sys.argv[3:]],int(sys.argv[1]))
