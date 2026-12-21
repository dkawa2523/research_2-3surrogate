from design import *
from make import physical
from solve import checks
def run(i):
    inp=inputs(i);c=context(i);J,b,L=inp
    w=physical(c);S=inflate(L,w)
    E,_=spatial.solve_sigma(spatial.current(N,J,b),S,tol=1e-9)
    assert checks(N,J,b,E,S)['res']<1.1e-9
    P=power(E,S)
    rng=np.random.default_rng(9418+c)
    samples={}
    for k in ('te3','tm3'):
        z=A[k][c]
        noise=rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)
        samples[k]=(z,noise*norm(z)/norm(noise))
    out=[]
    for level in (0.,1e-6,1e-5,1e-4,1e-3):
        data0={k:(a+level*u).astype('c8')[None,:] for k,(a,u) in samples.items()}
        p=data(data0,0)
        X,U=field(inp,p,fast)
        Z=power(X,U)
        out.append([i,c,level,norm(Z-P)/norm(P),np.mean(abs(p[:3,1:]/w[:3,1:]-1)),np.mean(abs(p[3:]/w[3:]-1))])
    return out
if __name__=='__main__':
    with Pool(4) as pp:rows=pp.map(run,cases)
    d=pd.DataFrame(sum(rows,[]),columns='i c noise P horiz axial'.split())
    print(100*d.groupby('noise')[['P','horiz','axial']].mean());d.to_csv('stress.csv',index=False)
