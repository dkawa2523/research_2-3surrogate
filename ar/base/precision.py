from lab import *
from pathlib import Path
# posthoc validation. never imported by fit.
folder=Path('../extra');folder.mkdir(exist_ok=True)
def point(label,g,i,site,S):
    import fcntl
    with open(folder/('.lock'+label),'w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return single(label,g,i,site,S)
def single(label,g,i,site,S):
    u=[float(i),*site,S];fn=folder/(label+'.npz')
    if fn.exists():
        v=np.load(fn);assert np.allclose(u,v['pt']);return float(v['j'])
    t=clock();q,z,profile=ref(u,g)
    np.savez(fn,pt=u,j=q,z=z,cpu=clock()-t)
    print(label,round(i,6),q,clock()-t,flush=True)
    return q
def fine():
    truth=pd.read_csv('../scores/truth.csv').J.values.reshape(32,9)
    tb=pd.read_csv('../scores/roots.csv');I=tb[['single','two']].values.ravel();out=[]
    for j,x in enumerate(I):
        site=sites[j//2];S=3.25*(j%2)
        y=point('r%02d'%j,'M',x,site,S)
        k=np.searchsorted(Iset,x)
        if truth[j,k]*y>0:k-=1
        x2=x-y*(Iset[k]-x)/(truth[j,k]-y)
        out.append([j,x,x2])
    pd.DataFrame(out,columns=['curve','M','Mrefined']).to_csv('../scores/refined.csv',index=False)
def diffgrid():
    I=pd.read_csv('../scores/roots.csv')[['single','two']].values.ravel();out=[]
    for k in (0,7,10,13):
        for l in (0,1):
            j=2*k+l;x=I[j];site=sites[k];S=3.25*l
            a,b=[point('h%02d_%d'%(j,i),'H',x+r,site,S)for i,r in enumerate((-.20,.20))]
            assert a*b<0
            out.append([k,l,x,x-.2-.4*a/(b-a)])
    pd.DataFrame(out,columns='site two M H'.split()).to_csv('../scores/grid.csv',index=False)
if __name__=='__main__':
    begin()
    if sys.argv[1]=='refine':fine()
    else:
        import fcntl
        with open(folder/'.mesh_lock','w')as file:
            fcntl.flock(file,fcntl.LOCK_EX)
            diffgrid()
