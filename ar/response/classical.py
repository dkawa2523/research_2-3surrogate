"""Shared directional Taylor expansion at 9 known equilibria, or all input coordinates at center."""
from problem import *
from scipy.sparse.linalg import LinearOperator,gmres
def rays(d,p):
    e=np.eye(d);U=list(e)
    if p>=2:U.extend([(e[i]+e[j])/2**.5 for i,j in it.combinations(range(d),2)])
    if p>=3:
        U.extend([(e[i]-e[j])/2**.5 for i,j in it.combinations(range(d),2)])
        U.extend([(e[i]+e[j]+e[k])/3**.5 for i,j,k in it.combinations(range(d),3)])
    A=np.stack(U);D=poly(A,terms(d,p))
    assert np.linalg.cond(D)<100
    return A,np.linalg.inv(D)
def expand_at(i,start,save='texp'):
    F,m=setup()
    tic=time.process_time();Y=periodic(m)
    z=np.zeros(5);x=bank()['x'][i]
    X=np.broadcast_to(x[...,None],(*x.shape,32))
    calls=0
    def res(x,a=z):
        nonlocal calls
        calls+=1
        return decomp(F(x,a,tol=2e-12),Y)
    r0=res(X)
    assert np.max(abs(r0))<1e-7
    C=[decomp(X,Y)]
    stats=[]
    def step(a,p):
        # The fixed-point update is a preconditioned residual with the same local root.
        aa=np.r_[np.zeros(start),a]
        u,v=(expand(poly(a,terms(len(a),j))[0].dot(C[j].reshape(len(C[j]),-1)).reshape(r0.shape),Y) if j<p else 0. for j in [1,2])
        def h(s):return res(X+s*u+s*s*v,z+s*aa)
        if p==1:
            d=.0003;rhs=(h(d)-h(-d))/(2*d)
        if p==2:
            d=.003;rhs=(h(d)+h(-d)-2*r0)/(2*d*d)
        if p==3:
            d=.012
            rhs=(h(d)-h(-d)-2*(h(.5*d)-h(-.5*d)))/(1.5*d**3)
        modes=[j for j in range(p+1) if (not start or (p-j)%2==0)]
        if not np.any(aa[2:]):modes=[0]
        if not np.any(aa[:2]):modes=[k for k in modes if (p-k)%2==0]
        shape=rhs[modes].shape
        def lift(vec):
            y=np.zeros_like(rhs);y[modes]=vec.reshape(shape);return y
        def mv(vec):
            if not np.any(vec):return vec
            t=(3e-5 if start and p%2 else 7.e-7)/abs(vec).max()
            return -((res(X+t*expand(lift(vec),Y))-r0)[modes]/t).ravel()
        b=rhs[modes].ravel();n0=calls
        tol=[0,7.e-6,1.5e-5,3.e-5][p]
        vec,flag=gmres(LinearOperator((b.size,b.size),matvec=mv,dtype=float),b,rtol=tol,maxiter=3,restart=28)
        if flag:raise RuntimeError((i,p,a,flag))
        return lift(vec)
    for p in range(1,4):
        A,B=rays(5-start,p)
        sol=np.stack([step(a,p) for a in A])
        C.append(np.tensordot(B,sol,axes=1))
        stats.append([p,calls,time.process_time()-tic])
        print(save,i,p,calls,round(stats[-1][-1],2),abs(C[-1]).max(),flush=True)
        np.savez_compressed(ROOT/f'models/{save}{i}.npz',**{f'c{j}':c for j,c in enumerate(C)},stats=stats,defect=abs(r0).max())
if __name__=='__main__':expand_at(1,0,'T')
