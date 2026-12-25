"""Fixed-budget projected residual operator. No training or prediction access to 3D roots."""
from problem import *
from scipy.stats import qmc
from collections import deque
from scipy.special import eval_chebyt
def idx(m,degree):
    return [t for p in range(degree+1) for t in terms(5,p) if sum(i>=2 for i in t)-m in (0,2,4)]
low=[idx(m,3) for m in range(6)]
high=[idx(m,5)[len(q):] for m,q in enumerate(low)]
def features(A,ix):
    a=np.atleast_2d(A)
    return np.stack([np.prod([eval_chebyt(t.count(i),a[:,i]) for i in set(t)],axis=0) if t else np.ones(len(a)) for t in ix],axis=1) if ix else np.empty((len(a),0))
def modes(m):return np.cos(np.arange(6)[:,None]*m.t)
def design(seed):
    # Smooth spatial perturbations with edge coverage, not test inputs.
    return -np.cos(np.pi*qmc.LatinHypercube(5,seed=seed).random(88))
def vec(C,B,Y):
    n=len(B[0])
    return (np.stack([a@b for a,b in zip(B,C)],-1)@Y).reshape(n,4,12,18,32)
def project(F,X,A,Y):
    return np.stack([(F(t,a).reshape(-1,32)@Y.T).T for t,a in zip(X,A)])*np.array([1.,2,2,2,2,2])[None,:,None]/32
def read_n(n):
    w=np.arange(n.shape[-2])+.5; t=(np.arange(n.shape[-1])+.5)*2*np.pi/n.shape[-1]
    return 200*((n*np.cos(t)).sum(axis=(-3,-1))@w)/(n.sum(axis=(-3,-1))@w)
def grad(X,Y):
    # d C / d(log n) including normalized readout.
    n=np.exp(X[:,0]);rho=n*(np.arange(18)+.5)[None,None,:,None]
    rho/=rho.sum((1,2,3),keepdims=True)
    dw=rho*(200*Y[1]-read_n(n)[:,None,None,None])
    return (dw.reshape(len(n),-1,32)@Y.T).transpose(0,2,1)
def select(A,Y,X,R,B,which,k=12):
    """Greedy orthogonal matching, each candidate orthogonalized against all retained terms.
    Scores use just residuals already evaluated, with or without derivative of density contrast."""
    g=grad(X,Y); chosen=[];stat=[]
    for m,(b,candidates) in enumerate(zip(B,high)):
        keep=[];U=features(A,candidates)
        q=np.linalg.qr(b,mode='reduced')[0];W=U-q@(q.T@U)
        for j in range(min(k,len(candidates))):
            norms=np.linalg.norm(W,axis=0)
            Z=W/np.maximum(norms[None,:],1.e-12)
            H=Z.T@R[:,m]
            if which=='goal':
                score=np.linalg.norm(Z*(g[:,m]@H[:,:216].T),axis=0)
            elif which=='state':score=np.linalg.norm(H,axis=1)
            elif which=='fixed':
                score=np.array([10*max(t.count(i) for i in set(t))-len(t) for t in candidates],float)
            else:raise KeyError(which)
            score[norms<1.e-6]=-1
            h=int(np.argmax(score));assert score[h]>=0
            keep.append(candidates[h]);stat.append([m,j+1,h,score[h],norms[h]])
            z=Z[:,h];W-=z[:,None]*(z@W)
        chosen.append(low[m]+keep)
    return chosen,np.array(stat)
def boxes(A,inds):return [features(A,ix) for ix in inds]
def pred(C,inds,A):return vec(C,boxes(A,inds),modes(grid()))
def fit(job):
    key,seed,steps=job
    F,m=setup(); tic=time.process_time();A=design(seed)
    Y=modes(m);inds=low;B=boxes(A,inds);L=[np.linalg.pinv(a) for a in B]
    cold=key.startswith('pure')
    rule=key.split('_')[1]
    if cold:
        r=m.particle(np.ones(m.shape),sys.modules['lab'].ph.nominal(3.).D)
        n0=(r/(r*m.v).sum()*m.vol*(11.5/16)**2)[...,0]
        ref=np.log(np.stack([n0,np.full_like(n0,2.2**2),np.ones_like(n0),np.ones_like(n0)])).reshape(1,-1)
        target=np.broadcast_to(ref,(len(A),864)).copy()
        target[:,:216]+=2*.36*.82*A[:,0,None]
    else:
        target=interpol(native(A))@bank()['x'].reshape(9,-1)
    C=[np.zeros((len(ix),864)) for ix in inds]
    C[0]=L[0]@target
    startcost=time.process_time()-tic
    hist=deque(maxlen=5);tr=[];stat=np.empty((0,5));logs=[];extras=0.
    for j in range(1,steps+1):
        tic=time.process_time();X=vec(C,B,Y)
        R=project(F,X,A,Y)
        if j==6 and rule!='cubic':
            ts=time.process_time()
            inds,stat=select(A,Y,X,R,B,rule)
            B=boxes(A,inds);L=[np.linalg.pinv(a) for a in B]
            C=[np.vstack([c,np.zeros((len(b)-len(c),864))]) for b,c in zip(inds,C)]
            extras=time.process_time()-ts
        if j==6:hist.clear()
        cuts=np.cumsum(list(map(len,inds)))[:-1]
        D=np.vstack([p@R[:,i] for i,p in enumerate(L)])
        V=np.vstack(C);P=V+D;W=P.copy()
        if hist:
            Z=np.stack([(r-D).ravel() for _,r in hist])
            coef=np.linalg.lstsq(Z@Z.T,-Z@D.ravel(),rcond=1.e-11)[0]
            for u,(old,r) in zip(coef,hist):W+=u*(old-P)
        hist.append((P,D));delta=.79*(W-V)
        S=abs(vec(np.split(delta,cuts),B,Y)).max()
        C=np.split(V+delta/max(1.,S/1.2),cuts)
        startcost+=time.process_time()-tic
        logs.append([j,j*len(A),startcost,np.mean(R**2)**.5,np.mean(D**2)**.5,extras])
        print(key,seed,j,round(startcost,3),logs[-1][3:5],flush=True)
        tr.append(np.vstack(C))
    np.savez(ROOT/f'models/{key}_{seed}.npz',A=A,stat=stat,logs=logs,**{f'v{j+1}':v for j,v in enumerate(tr)})
def load(key,seed):
    with np.load(ROOT/f'models/{key}_{seed}.npz') as h:
        marks=h['stat']
        for j,row in enumerate(h['logs'],1):
            inds=low if j<6 else [l+[high[m][int(t[2])] for t in marks if int(t[0])==m] for m,l in enumerate(low)]
            yield j,np.split(h[f'v{j}'],np.cumsum(list(map(len,inds)))[:-1]),inds,row
if __name__=='__main__':
    with get_context('fork').Pool(5,maxtasksperchild=1) as pool:
        pool.map(fit,[(key,int(sys.argv[1]),15) for key in sys.argv[2:]],chunksize=1)
