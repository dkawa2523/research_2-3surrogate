from band import *
store=Path('../task')
def umat(q):return basis(inputs(q),35)[:,:29]
def implicit(q,w):
    ar=(umat(q)@w[:,:12*18*13]).reshape(-1,13)@T.T
    return (np.log(drive_avg(np.exp(ar.reshape(-1,12,18,32)).mean(-1)))-1.)/.75
def vmat(q,w,kind,co=None):
    u=inputs(q)
    if kind=='state':eta=model(q,co)[-1]
    elif kind=='self':eta=implicit(q,w)
    elif kind=='current':eta=u[:,0]
    else:raise ValueError(kind)
    return (u[:,5:6]**2)*np.c_[np.ones(len(u)),u[:,1],u[:,4],eta]
def singlefit(job):
    mode,p=job
    file=store/f'{mode}{p}.npz'
    if file.exists():return
    start();fn=phys();tic=clock()
    u=umat(single);Q,R=np.linalg.qr(u)
    if mode=='warm':
        c=np.load(d/'old.npz')['co']
        b=model(single,c)[2];b=np.broadcast_to(b[...,None],b.shape+(32,)).reshape(len(b),-1)
    else:
        assert mode=='cold'
        mesh=m.getop(G).mesh
        a=mesh.particle(np.ones(mesh.shape),ph.nominal(3.).D)
        n=a/(a*mesh.v).sum()*mesh.vol;one=np.ones_like(n)
        b=np.broadcast_to(np.log(np.stack([n,one*2.2**2,one,one])),(len(single),4)+mesh.shape).copy()
        b[:,0]+=2*np.log(single[:,0,None,None,None]/16.)
        b=b.reshape(len(single),-1)
    W=Q.T@cut(b);hist=deque(maxlen=7);logs=[];save={};cpu=clock()-tic
    for it in range(1,19):
        tic=clock();f=fn(single,full(Q@W),p);g=Q.T@cut(f)
        W=accelerate(W,g,Q,hist);cpu+=clock()-tic
        logs.append([it,40*it,cpu,np.sqrt(np.mean(g**2)),np.sqrt(np.mean(f**2))])
        print(mode,p,*logs[-1],flush=True)
        if it in (4,7,10,14,17,18):
            save[f'w{it}']=np.linalg.solve(R,W)
            if it==14:np.savez(file.with_name(f'init{mode}{p}.npz'),x=full(Q[j0]@W))
    np.savez(file,logs=logs,**save)
def pairfit(job):
    mode,p,gset=job
    file=store/f'delta{mode}{p}.npz'
    if file.exists():return
    start();fn=phys()
    a=np.load(store/f'{mode}{p}.npz');w=a['w14']
    x0=np.load(store/f'init{mode}{p}.npz')['x']
    tic=clock();f0=fn(single[j0],x0,p);df=fn(twin,x0,p)-f0;common=clock()-tic
    save={}
    for kind in gset:
        tic=clock()
        c=np.load(d/'old.npz')['co'] if kind=='state' else None
        Qv,Rv=np.linalg.qr(vmat(twin,w,kind,c));logs=[]
        V=np.zeros((4,w.shape[1]));hist=deque(maxlen=7)
        for it in range(1,17):
            F=df if it==1 else fn(twin,x0+full(Qv@V),p)-f0
            g=Qv.T@cut(F);V=accelerate(V,g,Qv,hist)
            logs.append([it,570+10*it,clock()-tic+common,np.sqrt(np.mean(g**2)),np.sqrt(np.mean(F**2))])
        save[kind]=np.linalg.solve(Rv,V);save['log'+kind]=logs
        print(mode,kind,p,*logs[-1],flush=True)
    np.savez(file,**save)
if __name__=='__main__':
    jobs=list(product(('cold','warm'),phases))
    with mp.get_context('fork').Pool(int(sys.argv[1]),maxtasksperchild=1)as pool:
        pool.map(singlefit,jobs,chunksize=1)
        pool.map(pairfit,[(mode,p,['current','self','state'])for mode,p in jobs],chunksize=1)
