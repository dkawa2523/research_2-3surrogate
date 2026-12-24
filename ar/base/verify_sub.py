"""Test-only counterfactual with a fresh full-physics baseline at every requested secant."""
from truth import *
def work(arg):
    p,j,k=arg
    dest=raw/f'counter_{p}_{j}_{k}.npz'
    if dest.exists():return str(dest)
    v=np.load(raw/f'r{p}_{2*j}.npz');f=np.load(Bdir/f'{k}{p}.npz')
    g=f['pred'][9].real.reshape(10,2,9)[j]
    h=v['J'][:9].real+g[1]-g[0]
    nc,x=roots(Iset,h);assert nc==1
    q=testpts.reshape(10,2,9,6)[j,:,0].copy();q[:,0]=x
    tic=clock();z,diag,vv=solve(q[0],p)
    u=np.load(A/f'single{p}_1.npz')['Wu'];w=np.load(A/f'{k}{p}.npz')['v10']
    dc=curve(q,p,u,w,k,data2d()[0],loadw(p,k)).real
    r=refine(Iset,h,x,z.real+dc[1]-dc[0])
    np.savez(dest,root=x,new=r,diag=diag,J=z,dy=dc[1]-dc[0],cpu=clock()-tic)
    return str(dest)
def report():
    f=pd.read_csv('../scores/cases.csv');f=f[(f.it==10)&f.method.isin(['density','free'])&f.I1.notna()].copy()
    f['E2']=[(float(np.load(raw/f'counter_{i.phi}_{i.case}_{i.method}.npz')['new'])-i.I1)*1000 for i in f.itertuples()]
    f.to_csv('../scores/counter.csv',index=False)
    print(f.groupby('method').E2.agg(lambda x:abs(x).mean()))
    a=f[f.errshift.notna()]
    print(a.groupby('method')[['errshift','E2']].agg(lambda x:abs(x).mean()))
    print(a.groupby(['phi','method'])[['errshift','E2']].agg(lambda x:abs(x).mean()))
if __name__=='__main__':
    if len(sys.argv)>1:
        start()
        jobs=[(p,j,k)for p,j,k in product(phases,range(10),['density','free'])if int(np.load(raw/f'r{p}_{2*j+1}.npz')['count'])==1]
        batch(work,jobs,int(sys.argv[1]))
    report()
