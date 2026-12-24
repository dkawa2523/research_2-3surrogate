from freeze import *
def solve(p,phi,g='M'):
    i,h,P,a,D,S=p;update(P,a)
    em=m.getop(g);src=ext(g,h,D,S,phi);old=em._circuit;em.last=None;em._circuit=lambda _:src
    try:
        x,z=m.forward(17,lambda n:loss(n,0.),coil(h),i,g,1.e-10)
        assert max(z[1:6])<2e-7 and z[7]<2e-8 and not em.failures
        v=polar(x[0]);return spec(v)*np.exp(-1j*np.deg2rad(phi))/v.mean(),z,v
    finally:em._circuit=old;em.last=None
def one(arg):
    phi,c=arg
    grid=testpts.reshape(-1,9,6)[c];J=[];zs=[];vs=[];times=[];points=[]
    fn=raw/f'r{phi}_{c}.npz'
    if fn.exists():return str(fn)
    def process(p):
        tic=clock();j,z,v=solve(p,phi)
        points.append(p);J.append(j);zs.append(z);vs.append(v);times.append(clock()-tic)
    for p in grid:process(p)
    n,x=roots(Iset,np.real(J));y=np.nan
    if n==1:
        p=grid[0].copy();p[0]=x;process(p)
        y=refine(Iset,np.real(J[:9]),x,J[-1].real)
    np.savez(fn,points=points,J=J,diag=zs,prof=vs,cpu=times,count=n,root=x,refined=y)
    return str(fn)+' '+str(round(sum(times),2))
if __name__=='__main__':
    assert (Bdir/'freeze.sha256').is_file()
    start()
    jobs=list(product(phases,range(20)))
    if len(sys.argv)>2:jobs=jobs[int(sys.argv[2])::int(sys.argv[3])]
    batch(one,jobs,int(sys.argv[1]))
