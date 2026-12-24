from scheme import *
import multiprocessing as mp
from probe import J
from pathlib import Path
def model(p,co,mode='state'):
    x=z4(p)
    u=np.c_[x,(p[:,4]-47)/2.5];s=p[:,5:6]/4.
    b=(Xmat(x)@co).reshape(len(p),4,12,18)
    eta=(np.log(drive_avg(np.exp(b[:,0])))-1)/.75
    if mode=='proxy':eta=x@prior_g()
    if mode=='legacy':u=inputs(p)[:,:5]
    U=np.c_[np.ones(len(p)),u,u*eta[:,None] if mode not in ('legacy','offset') else u*u]
    V=s*s*np.c_[np.ones(len(p)),u[:,1],u[:,4],eta]
    return U,V,b,eta
def fit(arg):
    key,phi,mode=arg
    name=f'{mode}_{key}_{phi}'
    dest=A/(name+'.npz')
    if dest.exists():return name
    tic=clock();start();fn=phys()
    f=np.load(d/f'{key}.npz');co=f['co'];c2=float(f['cpu']);design=float(f['choose'])
    U,_,b,_=model(single,co,mode)
    _,V,_,_=model(twin,co,mode)
    Q,R=np.linalg.qr(U);Qv,Rv=np.linalg.qr(V)
    assert np.linalg.matrix_rank(U)==11 and np.linalg.matrix_rank(V)==4
    B=np.broadcast_to(b[...,None],b.shape+(32,)).reshape(len(b),-1).copy()
    W=np.zeros((11,N))
    if mode in ('legacy','initstate'):
        W=Q.T@B;B*=0.
    hist=deque(maxlen=7);logs=[]
    for it in range(1,15):
        Y=Q@W+B;F=fn(single,Y,phi)
        delta=Q.T@F
        W=accelerate(W,delta,Q,hist)
        logs.append([it,40*it,clock()-tic,np.sqrt(np.mean(delta**2)),np.sqrt(np.mean(F**2))])
        print(name,*logs[-1],flush=True)
    X0=Q[j0]@W+B[j0];f0=fn(single[j0],X0,phi)
    v=np.zeros((4,N));hist.clear()
    save=dict(wu=np.linalg.solve(R,W))
    for it in range(1,17):
        F=fn(twin,X0+Qv@v,phi)-f0
        delta=Qv.T@F;v=accelerate(v,delta,Qv,hist)
        if it in (6,10,16):save[f'v{it}']=np.linalg.solve(Rv,v)
        logs.append([14+it,570+10*it,clock()-tic,np.sqrt(np.mean(delta**2)),np.sqrt(np.mean(F**2))])
    print(name,*logs[-1],flush=True)
    np.savez(dest,**save,co=co,logs=logs,cond=[np.linalg.cond(R),np.linalg.cond(Rv)],cost=[design,c2,clock()-tic])
    return name
phases=(0,45,90)
main=('rotate','old','D','D9','tiltD','flip','half','star')
if __name__=='__main__':
    if sys.argv[1]=='main':
        jobs=[(k,p,'state')for k in main for p in phases]
    else:
        jobs=[(k,p,mode) for mode,k in [('legacy','rotate'),('legacy','D'),('offset','rotate'),('proxy','rotate'),('initstate','rotate')] for p in phases]
    with mp.get_context('fork').Pool(int(sys.argv[2]),maxtasksperchild=1) as pool:pool.map(fit,jobs,chunksize=1)
