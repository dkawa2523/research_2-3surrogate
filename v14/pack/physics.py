"""2D only. All processing of a case starts from the raw cylinder temperature."""
from heat import np,M,nnls,norm,cyl,N
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve_banded
from functools import lru_cache
from response import green
r,ls,V,s=cyl()
load=.05+(r>.65)*1.
qall=(load*s)@V
q,l=qall[:8],ls[1:8]
mu=l[0]
W=s[:,None]*V[:,:8]
B=np.eye(16)[np.arange(48)//3]
D=np.eye(N)-np.eye(N,k=1)
upper=np.triu(np.ones((N,N)),1)
iden=np.eye(N)
def cov(n,h):
    if h==0:return np.eye(n)
    f=gaussian_filter1d(np.eye(n),h,axis=0)
    return f@f.T
def radial():
    H=(V/s[:,None])@(qall[:,None]/(1+ls[:,None]/np.geomspace(.01,1.e8,100)))
    U=np.linalg.svd(H,full_matrices=False)[0][:,:18]
    P=np.ascontiguousarray(np.eye(96)-U@U.T)
    def record(dz,dr):
        Cz=cov(48,dz);Cr=cov(96,dr)
        Cz/=np.trace(Cz)/N
        Cr/=np.dot(s*s,np.diag(Cr))
        return np.trace(P@Cr)*N, Cz, W.T@Cr@W
    return P,record(0,0),record(1.65,4.)
P,white,smooth=radial()
def observations(Y):
    n=Y@P
    energy=(n*n).sum()
    rho=(n[1:]*n[:-1]).sum()/max(energy,1.e-40)
    model=smooth if rho>.5 else white
    scale=np.sqrt(energy/model[0])
    total=norm(Y*s)/np.sqrt(N)
    if scale<total*1.e-7:scale=0.
    return (Y@W).T.copy(),scale,model[1],model[2],rho,scale/total
def pack(m,x):
    return np.concatenate([m,x]).astype('<f4').tobytes()
def design(t):
    m=t[0]/q[0];G=M(m)
    X=(G@(t[1:,:,None]*B)).reshape(-1,16)
    y=((q[1:,None]*m-t[1:])/l[:,None]).ravel()
    return m,G,X,y
def options(t,scale,Cz,Cq):
    m=t[0]/q[0]
    u=t[1]/q[1]
    a0=max(1.e-8,(m[0]-u[0])/(mu*(m@u)))
    beta=q[1]/q[0]
    rad=Cq[1,1]+beta**2*Cq[0,0]-2*beta*Cq[0,1]
    eta=scale*np.sqrt(rad*Cz.sum()/N)/mu
    return a0,eta
def fitX(X,y,b=None,gamma=0.,a0=0.,count=7):
    A=X[:count*N];h=y[:count*N]
    if b is not None:
        A=A.copy();h=h.copy();f=np.sqrt(b+1.)
        A[b::N]*=f;h[b::N]*=f
    if gamma>0:
        A=np.vstack((A,gamma*np.eye(16)))
        h=np.r_[h,np.full(16,gamma*a0)]
    return nnls(A,h)[0]
def weight(YY):
    t,scale,Cz,Cq,rho,sigma=observations(YY)
    a0,eta=options(t,scale,Cz,Cq)
    return design(t),t,scale,Cz,Cq,rho,sigma,a0,eta
def regular(YY,b=None):
    (m,G,X,y),t,scale,Cz,Cq,rho,sigma,a0,eta=weight(YY)
    return pack(m,fitX(X,y,b,eta/a0,a0))
def mv(v):
    return np.diag(v.cumsum())+upper*v
def jacfit(t,G,X,y,x,b=None):
    # differentiate NNLS at a fixed active set with respect to the eight raw modes
    live=np.flatnonzero(x>0)
    A=X[:,live];Ba=B[:,live];a=B@x
    w=np.ones(N)
    if isinstance(b,np.ndarray):w=b
    elif b is not None:w[b]=b+1.
    A0=(A.reshape(7,N,-1)*w[None,:,None]).reshape(7*N,-1)
    hess=A.T@A0
    resid=(y-X@x).reshape(7,N)*w
    J=np.zeros((len(live),8,N))
    for j in range(7):
        d=A0[j*N:(j+1)*N].T
        J[:,0]+=d@(q[j+1]/l[j]*iden-mv(t[j+1]*a))+(Ba.T*t[j+1])@mv(resid[j])
        J[:,j+1]=Ba.T*(G@resid[j])-d@(iden/l[j]+G*a)
    J[:,0]/=q[0]
    ans=np.zeros((16,8,N))
    ans[live]=np.linalg.solve(hess,J.reshape(len(live),-1)).reshape(len(live),8,N)
    return ans
def inv(m,a):
    # Neumann top / Robin bottom Green matrix of the archive's first nonzero radial mode
    c=1/(D@m)
    band=np.array([np.r_[0.,-c[:-1]],c+np.r_[0.,c[:-1]]+mu*a,np.r_[-c[:-1],0.]])
    return solve_banded((1,1),band,iden,check_finite=False)
def gradK(m,G,v):
    return ((G@D.T)*((D@v)/(D@m)**2))@D
def reference(m,u):
    H=green(m,u)
    k=D.T@((1/(D@m))[:,None]*D)
    bh=k+np.diag((iden[:,0]-k@u)/u)
    return H,bh,gradK(m,H,u)
def target_jac(m,u,ref,b):
    H,bh,g0=ref;h=H[:,b]
    v=H*(h/u)
    J0=(gradK(m,H,h)-v@bh@g0)/q[0]
    J1=v@bh/q[1]
    return h,J0,J1
def difference(t,G,X,y,b,x0,x1,ref,J0,F0,scale,Cz,Cq,cached=None):
    m=t[0]/q[0];u=t[1]/q[1]
    F1,J1=(inv(m,B@x1),jacfit(t,G,X,y,x1,b)) if cached is None else cached
    v1=F1[:,b];v0=F0[:,b]
    h,P0,P1=target_jac(m,u,ref,b)
    unc=((v1-h)**2).sum()-((v0-h)**2).sum()
    def tr(F,v,J):
        Z=-mu*(F*v)@B
        A=gradK(m,F,v)/q[0]
        def contract(j,P):
            d=Z@(J.transpose(0,2,1)@Cq[:,j])+Cq[0,j]*A
            return ((d@Cz)*P).sum()
        return contract(0,P0)+contract(1,P1)
    correction=2.*scale**2*(tr(F1,v1,J1)-tr(F0,v0,J0))
    return unc,correction
def credibility(t,m,Cz,Cq,scale,a0,b):
    # proxy of the contribution of one cell to the integrated balance vs amplified noise
    rho=q[1]/q[0]
    var=Cq[1,1]+rho*rho*Cq[0,0]-2*rho*Cq[0,1]
    eta=scale*np.sqrt(Cz[b,b]*var)/mu
    chi=a0*abs(t[1,b])*np.median(m[:-1]-m[1:])
    return (b+1)*(eta/max(chi,1.e-16))**2
def deploy(Y,b=None):
    (m,G,X,y),t,scale,Cz,Cq,rho,sigma,a0,eta=weight(Y)
    priority=None if b is None or credibility(t,m,Cz,Cq,scale,a0,b)>=1. else b
    return pack(m,fitX(X,y,priority,eta/a0,a0))
