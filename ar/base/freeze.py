from trainpair import *
import hashlib
def roots(x,j):
    p=np.flatnonzero(np.signbit(j[:-1])!=np.signbit(j[1:]))
    if len(p)!=1:return len(p),np.nan
    i=p[0];return 1,x[i]-j[i]*(x[i+1]-x[i])/(j[i+1]-j[i])
def refine(x,j,a,b):
    if not np.isfinite(a):return np.nan
    i=min(len(x)-1,np.searchsorted(x,a));i-=int(b*j[i]>0)
    return a-b*(x[i]-a)/(j[i]-b) if b!=0. else a
def lock():
    co=data2d()[0]
    pd.DataFrame(testpts,columns='I H P a D S'.split()).to_csv(Bdir/'tests.csv',index=False)
    assert all(set(t[:,i]).isdisjoint(testpts[:,i]) for i in (1,2,3,4))
    rows=[]
    for phi,k in product(phases,methods):
        init=int(not k.startswith('direct'));u=np.load(A/f'single{phi}_{init}.npz')['Wu']
        b=np.load(A/f'{k}{phi}.npz')
        name={'direct':'current','direct17':'wide'}.get(k,k)
        w=loadw(phi,name)
        f=np.load(Bdir/f'{k}{phi}.npz')
        for n in (10,16):
            j=f['pred'][n-1].reshape(-1,9).real
            tic=clock();z=np.array([roots(Iset,y)for y in j])
            p=testpts[::9].copy();p[:,0]=np.nan_to_num(z[:,1],nan=11.5)
            jj=curve(p,phi,u,b['v'+str(n)],name,co,w)
            r=[refine(Iset,y,a,x.real)for y,a,x in zip(j,z[:,1],jj)]
            cpu=clock()-tic
            for i,(q,a) in enumerate(z):rows.append([phi,k,n,i,int(q),a,jj[i].real,jj[i].imag,r[i],cpu])
    pd.DataFrame(rows,columns='phi method iter curve count root jreal jimag refined extra'.split()).to_csv(Bdir/'forecast.csv',index=False)
    paths=[p for p in Bdir.glob('*') if p.suffix not in ('.sha256',)]+[Path(x+'.py')for x in ('core','probe','trainpair','freeze','truth')]+[d/'design.npz',d/'nine.npz',Path('../protocol.md')]+list(A.glob('*.npz'))
    (Bdir/'freeze.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n'for p in sorted(paths)))
if __name__=='__main__':lock()
