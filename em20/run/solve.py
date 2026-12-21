from model import *
from scipy.sparse.linalg import LinearOperator,gmres

def rhs(n,J,b):
    if J.ndim==4:return -1j*om*J
    F=np.zeros((3,n,n,n),complex)
    F[:2,:,:,b]=-1j*om*n*ht(J,True)
    return F

def solve(n,J,b,m,s,tol=1e-11):
    _,k,_,a,_,_,_=geom(n)
    q=1/(ksq(k)+1j*om)
    col=k*(k[2]/(1j*om))
    col[2]+=1
    col*=q
    d=1j*om*(s-1)
    scale=col*(d/(1+d*col[2]))
    def inv(v):
        W=zt(ht(v))
        W=(W+k*(np.einsum('i...,i...->...',k,W)/(1j*om)))*q
        if s!=1:W-=scale*W[2]
        return ht(zt(W,True),True)
    F=rhs(n,J,b)
    D=1j*om*((a-1)+m)
    B=np.zeros_like(F)
    def mv(x):
        B[:2]=x.reshape(2,n,n,n)
        return x+(D*inv(B)[:2]).ravel()
    g=F[:2].ravel()
    if J.ndim==4:
        vertical=np.zeros_like(F);vertical[2]=F[2]
        g=g-(D*inv(vertical)[:2]).ravel()
    op=LinearOperator((len(g),len(g)),mv,dtype=complex)
    history=[]
    sol,info=gmres(op,g,rtol=tol,atol=0,restart=26,maxiter=20,callback=history.append,callback_type='pr_norm')
    if info:raise RuntimeError(info)
    B[:2]=sol.reshape(2,n,n,n);B[2]=F[2]
    return inv(B),len(history)

def conductivity(n,m,s):
    S=np.full((3,n,n,n),float(s));S[:2]=geom(n)[3]+m
    return S

def checks(n,J,b,E,S):
    # Independent physical-domain -Laplacian + grad div, tangential zero, normal reflection.
    from screen import div
    F=rhs(n,J,b);A=np.zeros_like(E)
    p=np.pad(div(E),((1,1),)*3)
    for i in range(3):
        u=E[i]
        w=0.
        for j in range(3):
            pad=[(0,0)]*3;pad[j]=(1,1)
            w=w-n*n*np.diff(np.pad(u,pad,mode=('edge' if j==i else 'constant')),2,axis=j)
        w+=n*np.diff(p,axis=i)[tuple(slice(None) if i==j else slice(0,n) for j in range(3))]
        for j in range(3):
            if j!=i:w[(slice(None),)*j+(0,)]=0
        A[i]=w
    I=S*E-F/(1j*om)
    return dict(res=norm(A+1j*om*I)/norm(F),cont=norm(div(I))/(n*norm(F/om)),
        balance=abs(np.vdot(E,I).real)/np.vdot(E,S*E).real)
