"""Only 2D records and known neutral physics required. No line shape, broadening or 3D input."""
from physics import *
walllimit=1.e-12
def basis(m,y):
    lam,V,U=m.diag(walllimit)
    return (U.T@(y*m.sv).transpose(2,0,1)@V).ravel()
def data(rec,m):
    n,T,P,u=rec
    S,a,b,L=factors(n,T,u,centre);D=centre[3]
    W=surface(m,centre)
    y=S-L*u-(D*m.div(m.faces(u))+W*u)/m.v
    M=graph(m,D*m.g,W+m.v*(L+a+b))
    rst=spsolve(M,np.c_[((a*u-y)*m.v).ravel(),(S*m.v).ravel()])
    return np.stack([basis(m,x) for x in [y,*(rst.T.reshape(2,*m.shape))]])
def interval(z,m,threshold=1e-4):
    # q = r_hat / Y_hat = 1/f. q nonincreasing, lambda*q nondecreasing
    L=m.diag(walllimit)[0].ravel();idx=np.argsort(L);L=L[idx]
    Z=z[:,idx];use=np.abs(Z[0])>threshold*np.max(abs(Z[0]))
    q=Z[1:,use]/Z[0,use]
    cons=np.column_stack((q,-np.diff(q),np.diff(q*L[use])))
    h,k=cons;lo=max(.30,np.max(-h[k>0]/k[k>0],initial=-np.inf));hi=min(.70,np.min(-h[k<0]/k[k<0],initial=np.inf))
    if np.any((k==0)&(h<0)):lo=1.;hi=0.
    return lo,hi,use.sum()
def two(Z):
    y,c,d=Z[0];a,b,e=Z[1]
    h=y*b-a*c;k=y*e-a*d
    return -k@h/(k@k),norm(k)
def estimate(rec,kind='auto',g='ax',threshold=1e-4):
    m=op(g).mesh
    Z=np.stack([data(x,m) for x in rec])
    lo,hi,count=interval(Z[0],m,threshold)
    B=(lo+hi)*.5 if lo<=hi else .5
    if kind=='two':B=np.clip(two(Z)[0],.30,.70)
    if kind=='mid':B=.5
    y,c,d=Z.transpose(1,0,2)
    R=c+B*d
    l=m.diag(walllimit)[0].ravel()
    # Each wavelength separately, no extrapolation of the hidden population across drives
    F=(y*R).sum(0)/(R*R).sum(0)
    use=np.isfinite(F)&(F>0)&(np.max(abs(y),0)>threshold*np.max(abs(y)))
    idx=np.flatnonzero(use);idx=idx[l[idx].argsort()]
    return B,l[idx],F[idx],(lo,hi,count)
def predict(l,L,F):
    return np.exp(np.interp(np.log(l),np.log(L),np.log(F)))
if __name__=='__main__':
    out=[]
    for a in range(6):
        r=np.load(f'lab/rec{a}.npz')['X']
        m=op('ax').mesh;z=np.array([data(x,m) for x in r])
        print(a,'beta2',two(z),two(z[[0,2]]),'ranges')
        for eps in [1e-2,1e-3,1e-4,1e-5,1e-6]:
            b,L,F,(lo,hi,k)=estimate(r[:1],threshold=eps);out.append([a,eps,k,lo,hi,b,*two(z),*two(z[[0,2]]),F[0],F[-1]])
            print(eps,k,round(lo,7),round(hi,7),F[0],F[-1])
    pd.DataFrame(out,columns='a eps n lo hi B pair condition inner strength F1 Flast'.split()).to_csv('lab/spectra.csv',index=False)

def stieltjes(records,g='ax',fixed=None):
    # 1/f = positive mixture, 1e5 scaling for conditioning.
    from scipy.optimize import nnls
    m=op(g).mesh;L=m.diag(walllimit)[0].ravel()
    Z=np.stack([data(x,m) for x in records])
    s=np.geomspace(L.min()*.1,L.max()*10,20)
    def basis(l):
        return np.concatenate([np.ones(l.shape+(1,)),L.min()/l[...,None],(s+L.min())/(s+l[...,None])],axis=-1)
    M=basis(L)
    A=[];b=[]
    for y,c,d in Z:
        w=norm(y)/1e5
        A.append(np.column_stack([y[:,None]*M/1e5,-d])/w)
        b.append(c/w)
    A=np.concatenate(A);b=np.concatenate(b)
    th=nnls(A,b,maxiter=1000)[0];B=np.clip(th[-1],.30,.70) if fixed is None else fixed
    if B!=th[-1]:th=np.r_[nnls(A[:,:-1],b-A[:,-1]*B,maxiter=1000)[0],B]
    return B,lambda l:1.e5/(basis(l)@th[:-1]),norm(A@th-b)/norm(b)
