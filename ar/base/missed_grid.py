"""Post hoc finer-grid check of the two missed layout / phase pairs. No training."""
from exam import *
dest=Path('../fine')
def item(arg):
    p,j=arg
    src=np.load(raw/f'v{p}_{j}.npz')
    root=float(src['refined'])
    obs=src['points'][0].copy()
    out=dest/f'g{p}_{j}.npz'
    if out.exists():return str(out)
    s=clock()
    xs=[7.5,8.5];v=[];diag=[]
    def query(i):
        obs[0]=i
        J,z,t=solve(obs,p,'H')
        v.append(J.real);diag.append(z)
    for i in xs:query(i)
    n,x=roots(np.array(xs),np.array(v));y=np.nan
    if n==1:
        query(x)
        y=refine(np.array(xs),np.array(v)[:2],x,v[-1]);xs.append(x)
    np.savez(out,phi=p,curve=j,medium=root,fine=y,I=xs,J=v,diag=diag,cpu=clock()-s)
    return str((p,j,root,y,clock()-s))
if __name__=='__main__':
    start();dest.mkdir(exist_ok=True);print(m.grids,flush=True)
    jobs=[(45,8),(45,9),(90,14),(90,15)]
    batch(item,jobs,int(sys.argv[1]))
    rows=[]
    for p,j in jobs:
        f=np.load(dest/f'g{p}_{j}.npz')
        rows.append([p,j//2,j%2,float(f['medium']),float(f['fine']),*f['J'][:2],f['diag'][:,1:6].max(),float(f['cpu'])])
    tab=pd.DataFrame(rows,columns='phi case split medium fine low high residual cpu'.split())
    print(tab);tab.to_csv('../scores/missed_grid.csv',index=False)
