"""Classical response through cubic in all variables plus 4th,5th for angular driver pairs.
Factorial scaling absorbed in coefficients. No access to 3D truth."""
from learn import *
from scipy.sparse.linalg import gmres,LinearOperator
from scipy.linalg import qr
def subset(p):
    return [t for t in terms(3,p) if len(set(t))<=2]
def rays(p):
    U=list(np.eye(3))
    for i,j in it.combinations(range(3),2):
        for t in np.arange(1,p)*np.pi/(2*p):
            U.append(np.cos(t)*np.eye(3)[i]+np.sin(t)*np.eye(3)[j])
    return np.array(U),np.linalg.inv(poly(U,subset(p)))
def base():
    return [np.load(ROOT/'models/T1.npz')[f'c{p}'] for p in range(4)]
def solve():
    F,m=setup();tic=time.process_time()
    C=base();Y=modes(m);X=expand(C[0],Y[:4])
    cost=np.load(ROOT/'models/T1.npz')['stats'][-1];calls=int(cost[1]);q=np.zeros(5)
    def res(x,a=q):
        nonlocal calls
        calls+=1
        return ((x1:=F(x,a,2e-12)).reshape(-1,32)@Y.T*np.r_[1.,2.,2.,2.,2.,2.]/32).T
    r=res(X);assert abs(r).max()<1.e-8
    def step(p,v):
        a=np.r_[0.,0.,v]
        co=[expand(np.tensordot(poly(a,terms(5,j))[0],C[j],axes=1),Y[:4]) for j in range(1,4)]
        if p==5:co.append((np.tensordot(poly(v,subset(4))[0],C[4],axes=1).T@Y).reshape(X.shape))
        def h(s):return res(X+sum(t*s**j for j,t in enumerate(co,1)),a*s)
        if p==4:
            d=.042
            rhs=(h(d)+h(-d)-4*(h(.5*d)+h(-.5*d))+6*r)/(1.5*d**4)
        if p==5:
            d=.074/3
            rhs=((h(3*d)-h(-3*d))-4*(h(2*d)-h(-2*d))+5*(h(d)-h(-d)))/(240*d**5)
        mi=np.arange(p%2,p+1,2);shape=rhs[mi].shape
        def lift(z):
            yy=np.zeros_like(r);yy[mi]=z.reshape(shape);return yy
        def mv(z):
            if not np.any(z):return z
            t=(3.e-5 if p==5 else 1.e-6)/abs(z).max()
            return -((res(X+t*(lift(z).T@Y).reshape(X.shape))-r)[mi]/t).ravel()
        b=rhs[mi].ravel()
        val,success=gmres(LinearOperator((b.size,b.size),matvec=mv,dtype=float),b,rtol=5e-5,maxiter=3,restart=28)
        assert success==0
        return lift(val)
    stats=[]
    for p in [4,5]:
        U,B=rays(p)
        print('angles condition',p,np.linalg.cond(B),flush=True)
        z=np.stack([step(p,v) for v in U])
        C.append(np.tensordot(B,z,axes=1))
        stats.append([p,calls,time.process_time()-tic+cost[2]])
        print(stats[-1],abs(C[p]).max(),flush=True)
        np.savez(ROOT/'models/high.npz',stats=stats,**{f'c{k}':C[k] for k in range(4,p+1)})
if __name__=='__main__':solve()
