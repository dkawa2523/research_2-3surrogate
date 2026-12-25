"""Estimator sees only (n,T,P,m+r), bulk/wall kinetics and constants."""
from physics import *
from scipy.optimize import least_squares
from response38 import Balance,Law
def infer(X,mode='balanced'):
    m=op('ax').mesh
    def residual(y):
        t=params(y)
        B,k,A,D,g=t;A*=1.e3
        W=surface(m,t);out=[]
        for n,T,P,u in X:
            S,a,b,L=factors(n,T,u,t)
            Y=(S-u*L)-(D*m.div(m.faces(u))+W*u)/m.v
            z=spsolve(graph(m,D*m.g,W+m.v*(A+L+a+b)),(m.v*(B*S+a*u)).ravel()).reshape(m.shape)
            out.extend((m.sv*(Y-A*z)/norm(m.sv*S)).ravel())
        return np.asarray(out)
    if mode=='constant':
        loss=[]
        for n,T,P,u in X:
            S,a,b,L=factors(n,T,u,centre)
            q=((m.v*(S-u*L)-surface(m,centre)*u).sum()/(m.v*u).sum())
            loss.append(q)
        return np.r_[0,0,np.mean(loss)*.001,centre[3:]]
    return params(least_squares(residual,np.zeros(5),bounds=(-1,1),ftol=1e-12,xtol=1e-12,gtol=1e-13).x)
def zlocal(t,n,T,u):
    if t[0]==0:return t[2]*1000*u
    S,a,b,L=factors(n,T,u,t)
    return (1000*t[2])*(t[0]*S+a*u)/(1000*t[2]+L+a+b)
class Local(Balance):
    def __init__(self,m,rec,t):
        self.t=t;self.m=m;self.g=Law(Pgas); self.g.dm=t[3]
        self.N=m.v.size
        self.x=rec[[0,1,3]].reshape(3,self.N)
        self.V=m.v.ravel();self.ws=surface(m,t).ravel()
        self.r=np.broadcast_to(m.r[None,:,None],m.shape).ravel()
        self.a=.5;self.q=0.
        self.G=sparse.csr_matrix((np.r_[np.ones(len(m.i)),-np.ones(len(m.i))],
                (np.r_[m.i,m.j],np.tile(np.arange(len(m.i)),2))),shape=(self.N,len(m.i)))
    def fun(self,x,a,q):
        R=super().fun(x,a,0.)
        R[2]+=self.V*zlocal(self.t,*x)
        return R
if __name__=='__main__':
    from records import world
    out=[]
    for i,(X,t) in enumerate(zip(np.load('obs_ax.npy'),world())):
        for idx in [[2],[0,1,2],[0,1,4],[0,1,5]]:
            t0=process_time()
            th=infer(X[idx])
            print(i,idx,np.round(th,7),abs((th-t)/half).max())
            out.append([i,','.join(map(str,idx)),process_time()-t0,*th,abs((th-t)/half).max()])
    pd.DataFrame(out,columns='i design cpu beta k A D g error'.split()).to_csv('fit43.csv',index=False)
