from probe import *
import multiprocessing as mp
import time
def loadw(phi,k):
    return np.array(json.loads((Bdir/f'probe{phi}.json').read_text())['3']['w']) if k=='free' else None
def curve(p,phi,wu,v,k,co,w):
    X=U(p)@wu[:,:N//4]+Dmat(p,k,co,w)@v[:,:N//4]
    return J(X,phi)
def fit(phi,method):
    tic=clock();start();fn=phys()
    init=int(method not in ('direct','direct17'))
    k={'direct':'current','direct17':'wide'}.get(method,method)
    f=np.load(A/f'single{phi}_{init}.npz')
    co=data2d()[0] if init else None
    w=loadw(phi,k)
    wu=f['Wu'];x0=f['X0'];f0=f['f0'];df=f['diff']
    Q,R=np.linalg.qr(Dmat(twin,k,co,w))
    hist=deque(maxlen=7);W=np.zeros((len(R),N));cpu=clock()-tic
    logs=[];preds=[];save={}
    for it in range(1,17):
        tic=clock()
        F=df if it==1 else fn(twin,x0+Q@W,phi)-f0
        delta=Q.T@F;W=accelerate(W,delta,Q,hist)
        v=np.linalg.solve(R,W)
        cpu+=clock()-tic
        tic=clock();pred=curve(testpts,phi,wu,v,k,co,w);q=clock()-tic
        logs.append([it,570+10*it,float(f['cpu']),float(f['c2']),cpu,q,np.sqrt(np.mean(delta**2)),np.sqrt(np.mean(F**2))])
        preds.append(pred);print(method,phi,*logs[-1],flush=True)
        if it in (10,16):save['v'+str(it)]=v
    np.savez(A/f'{method}{phi}.npz',**save)
    np.savez(Bdir/f'{method}{phi}.npz',logs=logs,pred=preds,rank=len(R)+11,cond=np.linalg.cond(R))
def secants(phi):
    tic=clock();f=np.load(A/f'single{phi}_1.npz')
    co=data2d()[0];y=dJ(f['X0'],f['diff'],phi)
    z=rank(y,co);z['cpu']=clock()-tic
    # only rank the four choices requiring no extra pilot.
    z['fixed_order']=[k for k in z['order'] if k!='free']
    (Bdir/f'sec{phi}.json').write_text(json.dumps(z,indent=1))
def batch1(arg):
    phi,k=arg
    return fit(phi,k)
methods=('geom','current','heat','density','shield','free','wide','direct','direct17')
if __name__=='__main__':
    # one new process per job so that physical setup is independent
    for phi in phases:secants(phi)
    with mp.get_context('fork').Pool(int(sys.argv[1]),maxtasksperchild=1) as pool:
        pool.map(batch1,[(phi,k)for k in methods for phi in phases],chunksize=1)
