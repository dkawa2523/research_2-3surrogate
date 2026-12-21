"""Weak symmetry breaking in the 24^3 PEC model. No training or fitting."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'run'))
from observation import N,np,pd,norm,power,layout
from solve import checks
import spatial
def pair(i,h):
    J,b,L=layout(i)
    F=spatial.current(N,J,b)
    def one(sign):
        S=np.full(F.shape,1.15)
        S[:2]+=h*np.array([0.,4.85,5.85])[L[:2]]
        z=(np.arange(N)+.5)/N
        S[2]=2.5+1.5*sign*np.sin(2*np.pi*z+.24)
        X,_=spatial.solve_sigma(F,S,tol=1e-11)
        r=checks(N,J,b,X,S)['res']
        P=power(X,S)
        return dict(E=X,Z=X[2],P=P,Pt=P.sum(),Pz=.5*S[2]*abs(X[2])**2),r
    x,r=one(1.);y,s=one(-1.)
    assert max(r,s)<1.1e-11
    gap=lambda label:norm(x[label]-y[label])/(norm(x[label])+norm(y[label]))
    return dict(i=i,h=h,E=gap('E'),Z=gap('Z'),P=gap('P'),Pt=gap('Pt'),
                Z_on_E=norm(x['Z']-y['Z'])/(norm(x['E'])+norm(y['E'])),
                Pz_on_P=norm(x['Pz']-y['Pz'])/(norm(x['P'])+norm(y['P'])),res=max(r,s))
if __name__=='__main__':
    hs=[1.,.25,.0625,.015625,.00390625,.0009765625]
    D=pd.DataFrame([pair(i,h) for h in hs for i in range(8)])
    D.to_csv('scaling.csv',index=False)
    m=D.groupby('h').mean().sort_index(ascending=False).drop(columns=['i','res'])
    print('Average two-world minimax or normalized difference')
    print(m.to_string())
    slope=np.log(m.iloc[-2]/m.iloc[-1])/np.log(4.)
    print('Slope at smallest h')
    print(slope)
