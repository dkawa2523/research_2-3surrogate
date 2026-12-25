"""Exploratory rotation-contrast projection. No access to reference fields."""
from experiment import *
import inspect
import experiment as exp
settings=[('quad','initFull'),('iso','initFull'),('iso','mean'),('iso','physics'),('iso','template')]
def grouped(seed):
    x=design(seed)
    z=np.repeat(x[:8],4,axis=0)
    z[:,8]+=np.tile(np.arange(4)*np.pi/2,8)
    return np.vstack([z,x[8:32]])
def projector(X):
    Z=realmatrix(columns(X)[1])
    beta=[int(i==2)+int(j==2)-int(k==2) for i,j in two for k in range(3)]
    sel=np.r_[np.zeros(27,dtype=bool),np.isin(beta,[-1,2])]
    mask=np.tile(np.arange(56)<32,2)
    L=Z[:,~sel];H=Z[:,sel]
    U=np.zeros((5,112));U[:,mask]=np.linalg.pinv(H[mask])
    np.testing.assert_allclose(U@L,0,atol=1.e-11)
    P=np.zeros((45,112));P[sel]=U
    P[~sel]=np.linalg.pinv(L)@(np.eye(112)-H@U)
    np.testing.assert_allclose(P@Z,np.eye(45),atol=1.e-10)
    Q=np.linalg.qr(Z,mode='reduced')[0]
    R=Q.T@Z@P
    np.testing.assert_allclose(R@Q,np.eye(45),atol=1.e-10)
    return R
def worker(job):
    mode,arm,s=job
    X=grouped(s);R=projector(X)
    def focused(y,B,Y):
        if mode=='quad':return project(y,B,Y)
        return project(y,[B[0],R.T,*B[2:]],Y)
    ns=vars(exp).copy()
    ns.update(design=grouped,project=focused)
    exec(inspect.getsource(exp.fit).replace("ROOT/'models'",f"ROOT/'{mode}'"),ns)
    ns['fit']((arm,s,12))
def preflight():
    for s in seeds:
        x=grouped(s);L,B,Q=matrices(x)
        R=projector(x)
        print(s,'condition',np.round(Q,2),'projection norm',round(np.linalg.norm(R,2),3))
        assert min(np.linalg.norm(x[:,None]-held()[None,:],axis=2).ravel())>.01
        for y in x:wall(y,grid())
if __name__=='__main__':
    preflight()
    if sys.argv[1]=='check':sys.exit()
    for md in ['quad','iso']:(ROOT/md).mkdir(exist_ok=True)
    jobs=[(md,a,s) for md,a in settings for s in seeds if not (ROOT/md/f'{a}_{s}.npz').exists()]
    if jobs:
        with get_context('fork').Pool(int(sys.argv[1]),maxtasksperchild=1) as p:p.map(worker,jobs,chunksize=1)
