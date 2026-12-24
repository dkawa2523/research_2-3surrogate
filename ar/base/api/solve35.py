from induction import *
def solve_bulk(em,gas,d,I,*,tol=1.e-6,limit=90,history=5,relax=.85,start=None):
    mesh=em.mesh
    if start is None:
        z=mesh.particle(np.ones(mesh.shape),gas.D)
        n=z/(z*mesh.v).sum()*mesh.vol*(I/16.)**2
        T=np.full_like(n,2.45)
    else:n,T=start
    hist=[];t0=perf_counter()
    for it in range(limit):
        P,jr,jp,Ir,pr,pin=em.field(n,T,gas,d,I)
        TT=mesh.temperature(n,T,P,gas,tol*.1)
        nn=mesh.particle(n*gas.rates(TT)[0],gas.D)
        y=np.stack([np.log(nn),2*np.log(TT)])
        x=np.stack([np.log(n),2*np.log(T)])
        f=y-x;err=abs(f).max()
        if err<tol:
            re=mesh.residual(n,T,P,gas)
            Pa=np.sum(P*mesh.v)
            return (n,T,P,jr,jp),[it+1,perf_counter()-t0,err,*re,Pa,pr,pin,abs(Ir),n.max(),T.min(),T.max()]
        hist.append((y,f))
        if len(hist)>history+1:hist.pop(0)
        if len(hist)>1:
            F=np.stack([(a[1]-f).ravel() for a in hist[:-1]])
            z=np.linalg.lstsq(F@F.T,-F@f.ravel(),rcond=1e-11)[0]
            y=y+sum(v*(u[0]-y) for u,v in zip(hist[:-1],z))
        u=x+np.clip(relax*(y-x),-1.3,1.3)
        n=np.exp(u[0]);T=np.exp(u[1]/2)
        if n.max()<1e-6 or n.max()>1e5:break
    raise ArithmeticError((I,d,gas,it,err,n.max(),T.min(),T.max()))
if __name__=='__main__':
    for g in [(12,8,1,6,0),(10,6,16,4,3),(14,9,24,5,4)]:
        a=Mesh(*g[:3]);em=Vacuum(a,*g[3:]);d=Loops() if a.nt>1 else Loops(dx=0,ar=0)
        sig=a.area.ravel()
        print(g,np.linalg.eigvalsh(em.A.T@(sig[:,None]*em.A)+em.B.T@(sig[:,None]*em.B))[[0,-1]],flush=True)
        for I in [7,14,26]:
            try:
                y,b=solve_bulk(em,nominal(4),d,I,tol=1.e-6)
                print(I,' '.join('%.4g'%k for k in b),flush=True)
            except ArithmeticError as e1:print(e1,flush=True)
