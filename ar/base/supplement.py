"""Exploratory controls after seeing the 15-field and the band results."""
from exam import *
dest=Path('../supp')
keys=('small','tiltD','rotate','D9')
size=29
th=(np.arange(32)+.5)*np.pi/16
T=np.stack([np.ones(32)/np.sqrt(32)]+[fn(k*th)/4 for k in range(1,7)for fn in [np.cos,np.sin]],axis=1)
assert np.linalg.norm(T.T@T-np.eye(13))<1e-10
def cut(X):
    return (X.reshape(-1,32)@T).reshape(len(X),-1)
def full(X):
    return (X.reshape(-1,13)@T.T).reshape(len(X),-1)
def shape(q,c):
    u=basis(inputs(q),35)[:,:size]
    v=model(q,c,'state')[1]
    return u,v
def estimate(q,p,w,v,co):
    b,z=shape(q,co)
    return J(full(b@w+z@v),p)
def train1(arg):
    global size
    k,p=arg;size=11 if k=='small' else 29;file=dest/f'w{k}{p}.npz'
    if file.exists():return str(file)
    tic=clock();start();fn=phys()
    key='old' if k=='small' else k
    a=np.load(d/f'{key}.npz');co=a['co']
    u=shape(single,co)[0];v=shape(twin,co)[1]
    Q,R=np.linalg.qr(u);Qv,Rv=np.linalg.qr(v)
    assert np.linalg.matrix_rank(R)==size
    b=model(single,co)[2];b=np.broadcast_to(b[...,None],b.shape+(32,)).reshape(len(b),-1)
    W=Q.T@cut(b);hist=deque(maxlen=7);logs=[]
    for it in range(1,15):
        f=fn(single,full(Q@W),p);g=Q.T@cut(f)
        W=accelerate(W,g,Q,hist);logs.append([it,40*it,clock()-tic,np.sqrt(np.mean(g**2)),np.sqrt(np.mean(f**2))])
        print(k,p,*logs[-1],flush=True)
    x0=full(Q[j0]@W);f0=fn(single[j0],x0,p)
    V=np.zeros((4,W.shape[1]));hist.clear()
    for it in range(1,17):
        F=fn(twin,x0+full(Qv@V),p)-f0
        g=Qv.T@cut(F);V=accelerate(V,g,Qv,hist)
        logs.append([14+it,570+10*it,clock()-tic,np.sqrt(np.mean(g**2)),np.sqrt(np.mean(F**2))])
    w=np.linalg.solve(R,W);v=np.linalg.solve(Rv,V);c=clock()-tic+a['cpu']+a['choose']
    np.savez(file,w=w,v=v,co=co,cpu=c,logs=logs,cond=np.linalg.cond(R))
    return str(file)
def pred():
    global size
    for k,p in product(keys,phases):
        size=11 if k=='small' else 29
        a=np.load(dest/f'w{k}{p}.npz')
        def f(q):return estimate(q,p,a['w'],a['v'],a['co'])
        for ds,q in [('new',fresh),('old',prevq)]:
            tic=clock();z=f(q).reshape(-1,9);n,x=np.array([roots(Iset,h.real)for h in z]).T
            b=q[::9].copy();b[:,0]=np.nan_to_num(x,nan=11.5);extra=f(b)
            r=[refine(Iset,h.real,u,e.real)for h,u,e in zip(z,x,extra)]
            np.savez(dest/f'{ds}_{k}_{p}.npz',J=z,count=n,root=x,refined=r,extra=extra,cpu=float(a['cpu'])+clock()-tic)
if __name__=='__main__':
    if len(sys.argv)>1:
        with mp.get_context('fork').Pool(int(sys.argv[1]),maxtasksperchild=1)as pool:
            pool.map(train1,list(product(keys,phases)),chunksize=1)
    pred()
