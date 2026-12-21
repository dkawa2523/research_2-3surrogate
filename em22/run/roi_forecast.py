"""No reference solves. Test switched mirror drives and a symmetric negative control."""
from slab22 import *
def shape(i,n=24):
    g=grid(n,n//3);d=g.d
    rng=np.random.default_rng(55021+i)
    z=(np.arange(d)+1)/d
    p=2+.65*np.cos(np.pi*z+rng.uniform(-1,1))
    # Two opposite-wound lobes, exactly related by rotation about z.
    a=(np.arange(n)+.5)/n
    X,Y=np.meshgrid(a,a,indexing='ij')
    rx,ry=rng.uniform(.17,.3),rng.uniform(.12,.20);c=rng.uniform(.22,.31)
    psi=np.maximum(0,1-((X-.5)/rx)**2-((Y-c)/ry)**2)**3
    psi=psi-psi[:,::-1]
    f=g.C.T@psi@g.C
    f[1::2,:]=0;f[:,::2]=0
    J=np.stack([g.k[None,:]*f,-g.k[:,None]*f])
    J=np.stack([J[1].T,J[0].T])/norm(J);b=round(n*(.5+(i%4)/12))
    u,v,r,s=rng.uniform([.24,.26,.09,.085],[.76,.74,.17,.19])
    D=np.zeros((2,d,n,n))
    for j in range(2):
        X,Y=np.meshgrid((np.arange(n)+.5*(j==0))/n,(np.arange(n)+.5*(j==1))/n,indexing='ij')
        D[j]=(4.+1.7*z[:,None,None])*np.exp(-((X-u)/r)**2-((Y-v)/s)**2)
    return g,p,J,b,D
def variants(i,n=24):
    g,p,J,b,D=shape(i,n)
    yield 'x',g,p,J,b,D
    yield 'y',g,p,np.stack([J[1].T,J[0].T]),b,D
    D[0,:,:,1:]=(D[0,:,:,1:]+D[0,:,:,1:][:,:,::-1])*.5
    D[1]=(D[1]+D[1,:,:,::-1])*.5
    yield 'sym',g,p,J,b,D
def forecasts():
    rows=[]
    for n,ids in [(24,range(16)),(36,range(4))]:
        for i in ids:
            for k,g,p,J,b,D in variants(i,n):
                # Only solve scalar transverse background, no axial conductivity.
                T,_=g.blocks(p,np.ones(g.d))
                u=-n*J[:,None]*g.lift(b)*np.linalg.inv(T)[g.uc][:,:,:,-1].transpose(2,0,1)
                U=g.hf(u,True)
                P=g.power(U,np.stack([p*g.h,p*g.h])[:,:,None,None])
                for w,m in g.weights().items():
                    z=g.testdiv(U,p,m)
                    pred=2 if z<1e-10 or (k=='sym' and w=='front') else 1
                    frac=(P*m).sum()/P.sum()
                    if w in ['left','front']:assert abs(frac-.5)<1e-11
                    rows.append([n,i,k,w,frac,z,pred])
                rows.append([n,i,k,'map',1.,np.nan,1])
    return pd.DataFrame(rows,columns='n i drive mask fraction indicator pred'.split())
if __name__=='__main__':
    d=forecasts();d.to_csv('roi_plan.csv',index=False)
    freeze('roi.sha','slab22.py model.py roi_forecast.py roi_plan.csv roi_protocol.md'.split())
    print(d.groupby(['drive','mask']).agg({'pred':'mean','indicator':'mean','fraction':'mean'}))
