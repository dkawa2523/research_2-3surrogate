"""Deliberate violation of the no-axial-current hypothesis. Compare two indistinguishable TE worlds."""
from observation import *
from solve import checks
import spatial
def case(job):
    i,eta,vertical=job
    J,b,L=layout(i);F=spatial.current(N,J,b)
    if vertical:F=F[[2,1,0]].swapaxes(1,3).copy()
    def ref(sign):
        S=np.full(F.shape,1.15)
        S[:2]+=eta*np.array([0.,4.85,5.85])[L[:2]]
        S[2]=2.5+1.5*sign*np.sin(2*np.pi*(np.arange(N)+.5)/N+.24)
        E,_=spatial.solve_sigma(F,S,tol=1.e-11)
        assert checks(N,F,b,E,S)['res']<1.1e-11
        P=power(E,S)
        return E[2],P,P.sum()
    u=ref(1.);v=ref(-1.)
    return [i,eta,vertical]+[norm(a-b)/(norm(a)+norm(b)) for a,b in zip(u,v)]
if __name__=='__main__':
    with Pool(4) as pool:
        out=pool.map(case,[(i,eta,1) for i in range(8) for eta in (1.,.25,.0625,.015625,.00390625,.0009765625)])
    x=pd.DataFrame(out,columns='i h vertical Z P Pt'.split())
    x.to_csv('vertical.csv',index=False)
    print(x.groupby('h').mean()*100)
