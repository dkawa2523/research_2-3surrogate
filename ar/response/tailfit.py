"""Remaining degree 4-5 physical interactions only: no change of the central jet through degree 3."""
from frozen import *
def phi(A,ix):return [poly(A,l) for l in ix]
def birth(A,Y,X,R,kind):
    g=grad(X,Y)
    B=A*[1,1,.5,.5,.5]
    h=grad(taylor(B,3),Y)
    ix=[]
    for m,ix0 in enumerate(high):
        # Candidate response functions are monomials, not Chebyshev functions.
        P=poly(A,ix0);Q=poly(B,ix0); chosen=[]
        for j in range(12):
            s=np.linalg.norm(P,axis=0);Z=P/np.maximum(s,1.e-11);Z2=Q/np.maximum(s,1.e-11)
            coef=Z.T@R[:,m]
            if kind=='H':
                rank=np.linalg.norm(Z*(g[:,m]@coef[:,:216].T)-2*Z2*(h[:,m]@coef[:,:216].T),axis=0)
            elif kind=='C':
                rank=np.linalg.norm(Z*(g[:,m]@coef[:,:216].T),axis=0)
            else:rank=np.linalg.norm(coef,axis=1)
            rank[s<1.e-5]=-1
            k=int(rank.argmax());assert rank[k]>=0
            chosen.append(ix0[k])
            z=Z[:,k];zh=Z2[:,k];prod=z@P
            P-=np.outer(z,prod);Q-=np.outer(zh,prod)
        ix.append(chosen)
    return ix
def fit_tail(kind):
    F,m=setup();tic=time.process_time()
    A=design(151);Y=modes(m)
    X0=taylor(A,3)
    X=X0.copy()
    n0,tc=np.load(ROOT/'models/T1.npz')['stats'][-1][1:]
    snapshots={};rows=[];hist=deque(maxlen=5)
    for j in range(1,7):
        R=project(F,X,A,Y)
        if j==1:
            ix=birth(A,Y,X,R,kind)
            B=phi(A,ix);L=[np.linalg.pinv(b) for b in B]
            ids=np.array([[high[mm].index(t) for t in u] for mm,u in enumerate(ix)])
            C=np.zeros((6,12,864))
        inc=np.stack([v@R[:,k] for k,v in enumerate(L)])
        P=C+inc;W=P.copy()
        if hist:
            D=np.stack([(r-inc).ravel() for _,r in hist])
            q=np.linalg.lstsq(D@D.T,-D@inc.ravel(),rcond=1.e-11)[0]
            for z,(p,r) in zip(q,hist):W+=z*(p-P)
        hist.append((P,inc))
        C=C+.79*(W-C)
        X=X0+vec(C,B,Y)
        rows.append([j,n0+88*j,tc+time.process_time()-tic,np.mean(R**2)**.5,abs(X-X0).max()])
        snapshots[f'v{j}']=C
        print(kind,np.round(rows[-1],7),flush=True)
    np.savez(ROOT/f'models/tail{kind}.npz',ids=ids,stats=rows,**snapshots)
def predict_tail(A,kind):
    a=np.load(ROOT/f'models/tail{kind}.npz')
    ix=[[high[m][i] for i in line] for m,line in enumerate(a['ids'])]
    for j,row in enumerate(a['stats'],1):
        v=a[f'v{j}']
        yield 'tail'+kind,j,int(row[1]),row[2],lambda v=v:taylor(A,3)+vec(v,phi(A,ix),modes(grid()))
if __name__=='__main__':
    with get_context('fork').Pool(3,maxtasksperchild=1) as p:p.map(fit_tail,['H','C','state'])
