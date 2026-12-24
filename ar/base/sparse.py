from operator_test import *
def grid(k):
    return T[:,:2*k+1]
def reconstruct(X,k):
    return (X.reshape(-1,2*k+1)@grid(k).T).reshape(len(X),-1)
def project(X,k):
    return (X.reshape(-1,32)@grid(k)).reshape(len(X),-1)
def val(w,q,k):
    x=reconstruct(umat(q)@w[:,:216*(2*k+1)],k)
    return (np.log(drive_avg(np.exp(x).reshape(len(q),12,18,32).mean(-1)))-1.)/.75
def Vmat(q,w,k,kind,co):
    u=inputs(q)
    eta=val(w,q,k) if kind=='self' else model(q,co)[-1]
    return u[:,5:6]**2*np.c_[np.ones(len(q)),u[:,1],u[:,4],eta]
def learn(job):
    k,p=job
    file=Path('../sparse')/f'k{k}_{p}.npz'
    if file.exists():return
    start();fn=phys();a=np.load(d/'old.npz');co=a['co']
    tic=clock();Q,R=np.linalg.qr(umat(single))
    b=model(single,co)[2];b=np.broadcast_to(b[...,None],b.shape+(32,)).reshape(len(b),-1)
    W=Q.T@project(b,k);hist=deque(maxlen=7);logs=[]
    for it in range(1,15):
        f=fn(single,reconstruct(Q@W,k),p);g=Q.T@project(f,k)
        W=accelerate(W,g,Q,hist);logs.append([it,40*it,clock()-tic,np.sqrt(np.mean(g**2)),np.sqrt(np.mean(f**2))])
        print(k,p,*logs[-1],flush=True)
    x0=reconstruct(Q[j0]@W,k);f0=fn(single[j0],x0,p);df=fn(twin,x0,p)-f0
    w=np.linalg.solve(R,W);common=clock()-tic
    save=dict(w=w,logs=logs)
    for kind in ('self','state'):
        tic=clock()
        Qv,Rv=np.linalg.qr(Vmat(twin,w,k,kind,co));V=np.zeros((4,W.shape[1]));hist.clear()
        for it in range(1,17):
            F=df if it==1 else fn(twin,x0+reconstruct(Qv@V,k),p)-f0
            g=Qv.T@project(F,k);V=accelerate(V,g,Qv,hist)
        save[kind]=np.linalg.solve(Rv,V);save['cpu'+kind]=clock()-tic+common
    np.savez(file,**save)
if __name__=='__main__':
    Path('../sparse').mkdir(exist_ok=True)
    jobs=[(4,0),(3,45),(4,90),(4,45),(2,0),(2,45),(2,90)]
    with mp.get_context('fork').Pool(int(sys.argv[1]),maxtasksperchild=1)as pool:
        pool.map(learn,jobs,chunksize=1)
