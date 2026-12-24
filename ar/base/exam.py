from run_doe import *
from probe import sets as prev
from freeze import roots,refine
from truth import solve
import hashlib
# H,P,a,D,S. Unseen structural combinations including edges.
new=[(26.7,2.56,.404,44.92,3.3),(28.15,2.71,.252,45.18,2.9),
     (26.35,3.31,.260,44.88,1.85),(30.65,3.02,.331,46.58,3.8),
     (33.35,3.39,.249,47.93,3.15),(35.3,2.79,.371,48.49,3.7),
     (29.3,3.26,.359,45.98,2.35),(32.3,2.62,.275,47.39,2.65)]
def points(sites):
    return np.array([[i,h,P,a,D,s]for h,P,a,D,S in sites for s in [0.,S]for i in Iset])
fresh=points(new);prevq=points(prev)
assert all(not set(fresh[:,j]).intersection(t[:,j]) for j in (1,2,3,4))
assert len({(h,D) for h,P,a,D,S in new})==len(new)
variants=[('state',k)for k in main]+[('legacy','old'),('legacy','rotate'),('legacy','D'),('offset','rotate'),('proxy','rotate'),('initstate','rotate')]
def runref(arg):
    phi,c=arg;ff=raw/f'v{phi}_{c}.npz'
    if ff.exists():return str(ff)
    grid=fresh.reshape(-1,9,6)[c]
    ps=[];js=[];zs=[];vs=[];ts=[]
    def add(q):
        tic=clock();j,z,v=solve(q,phi);ps.append(q);js.append(j);zs.append(z);vs.append(v);ts.append(clock()-tic)
    for q in grid:add(q)
    n,a=roots(Iset,np.real(js));r=np.nan
    if n==1:
        q=grid[0].copy();q[0]=a;add(q);r=refine(Iset,np.real(js[:9]),a,js[-1].real)
    np.savez(ff,points=ps,J=js,diag=zs,prof=vs,cpu=ts,count=n,root=a,refined=r)
    return str(ff)+' cpu '+str(round(sum(ts),3))
def coeffs(mode,key,phi,it=16):
    if (mode,key)==('legacy','old'):
        u=np.load(f'../archive/single{phi}_1.npz');v=np.load(f'../archive/density{phi}.npz')
        f=np.load(d/f'density{phi}.npz')
        return dict(wu=u['Wu'],v=v[f'v{it}'],co=np.load(d/'old.npz')['co'],cost=[0,float(u['c2']),float(u['cpu'])+f['logs'][it-1,4]],logs=u['logs'])
    f=np.load(A/f'{mode}_{key}_{phi}.npz')
    return {**dict(f),'v':f[f'v{it}']}
def forecast(q,m,p,f,fields=False):
    u,v,b,eta=model(q,f['co'],m);n=N if fields else N//4
    y=u@f['wu'][:,:n]+v@f['v'][:,:n]
    if m not in ('legacy','initstate'):
        y=y.reshape(len(q),-1,12,18,32);y+=b[:,:y.shape[1],:,:,None];y=y.reshape(len(q),n)
    return J(y,p) if not fields else y.reshape(-1,4,12,18,32)
def evaluate(q,m,p,f):
    tic=clock();z=forecast(q,m,p,f).reshape(-1,9)
    n,a=np.array([roots(Iset,x.real)for x in z]).T
    qt=q[::9].copy();qt[:,0]=np.nan_to_num(a,nan=11.5)
    extra=forecast(qt,m,p,f)
    r=np.array([refine(Iset,x.real,u,e.real)for x,u,e in zip(z,a,extra)])
    return dict(J=z,count=n,root=a,refined=r,extra=extra,qcpu=clock()-tic)
def freeze():
    for m,k in variants:
        for p in phases:
            f=coeffs(m,k,p);assert len(f['wu'])==11 and len(f['v'])==4
            for ds,q in [('new',fresh),('old',prevq)]:
                out=evaluate(q,m,p,f)
                if (m,k,ds)==('legacy','old','old'):
                    assert np.max(abs(out['J'].ravel()-np.load(d/f'density{p}.npz')['pred'][-1]))<1e-12
                np.savez(Bdir/f'{ds}_{m}_{k}_{p}.npz',**out,cost=f['cost'])
    savehash('forecast',list(Bdir.glob('*.npz'))+list(A.glob('*.npz')))
def savehash(k,ps):
    (Bdir/(k+'.sha256')).write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n'for p in sorted(ps)))
if __name__=='__main__':
    if sys.argv[1]=='plan':
        for key,q in [('new',fresh),('old',prevq)]:
            pd.DataFrame(q,columns='I H P a D S'.split()).to_csv(d/f'{key}_test.csv',index=False)
        savehash('plan',list(Path('.').rglob('*.py'))+[Path('env.sh'),Path('../protocol.md')]+list(d.glob('*.npz'))+list(d.glob('*.csv')))
    elif sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='reference':
        assert (Bdir/'plan.sha256').exists()
        start();jobs=list(product(phases,range(16)))
        batch(runref,jobs[int(sys.argv[3]):int(sys.argv[4])],int(sys.argv[2]))
