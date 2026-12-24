from lab import *
from features9 import *
from scipy.linalg import qr
def design():
    # D-optimal subset selected solely from normalized external parameters.
    g=2*qmc.LatinHypercube(5,seed=938).random(1536)-1
    g=np.r_[g,np.array(list(product([-1.,1.],repeat=5)))*.9]
    pts=mid+half*np.c_[g,g[:,0]*0]
    M=basis(inputs(pts),41)[:,:35]
    s=qr(M.T,pivoting=True,mode='economic')[2][:35]
    i=np.r_[s, np.argsort((g*g).sum(1))[:5]]
    assert len(set(i))==40
    t=pts[i]
    B=basis(inputs(t),7)[:,:6]
    j=qr(B.T,pivoting=True,mode='economic')[2][:6]
    j=np.r_[j,[a for a in range(40) if a not in j][:4]]
    b=t[j].copy();b[:,5]=4.
    c=np.eye(len(t)+len(b));c[40+np.arange(len(j)),j]=-1
    return np.r_[t,b],c
if __name__=='__main__':
    t,c=design()
    for nm,p in [('train',t),('query',queries),('axis',axis)]:
        pd.DataFrame(p,columns='I H P a D S'.split()).to_csv(d/(nm+'.csv'),index=False)
    np.savez(d/'design.npz',t=t,C=c)
    print(t.shape)
    f=np.load(d/'nine.npz');co=bcoef(f['pts'],f['X'])
    for k in methods:
        u,b=state(t,k,co)
        print(k,u.min(0).round(3),u.max(0).round(3),[round(np.linalg.cond(c@basis(u,r)),1)for r in ranks])
