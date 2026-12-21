"""Offline PEC single-edge test of local heat turnover. Run beside ../run."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"run"))
from observation import layout, N, np, norm, power, pd
from solve import checks
import spatial

def run(i):
    J,b,L=layout(i)
    # Deliberately hold all other parameters fixed. A diagonal perturbation on one host z edge.
    S=np.array([1.15,6.,7.,1.2,3.,3.])[L]
    F=spatial.current(N,J,b)
    E,_=spatial.solve_sigma(F,S,tol=1e-10)
    j=(2,*np.unravel_index(np.argmax(abs(E[2])*(L[2]==3)),E[2].shape))
    # Select greatest Ez among host edges at 1.2. Evaluate the diagonal of the inverse
    # by one separate reference solve. NO additional solve in any predictor.
    g=np.zeros_like(E)
    g[j]=-1
    inv,_=spatial.solve_sigma(g,S,tol=1e-10)
    z=1/inv[j]-S[j]
    c=E[j]*(S[j]+z)
    a=abs(z)
    t=a*a/4
    points=[1.,2.,3.,3.5,4.]
    if 1<a<4: points+= [t,a]
    data={}
    for s in points:
        T=S.copy(); T[j]=s
        x,_=spatial.solve_sigma(F,T,tol=1e-10)
        p=.5*s*abs(x[j])**2
        data[s]=(x[j],p,power(x,T),abs(x[j]*(s+z)/c-1),checks(N,J,b,x,T)['res'])
    info=dict(i=i,ix=j[1],iy=j[2],iz=j[3],re=z.real,im=z.imag,turn=a,
              err=max(v[3] for v in data.values()),res=max(v[4] for v in data.values()))
    if 1<a<4:
        u,v=data[t],data[4.]
        assert data[a][1] > max(data[x][1] for x in points if x!=a)
        info.update(t=t,Ez_gap=abs(u[0]-v[0])/(abs(u[0])+abs(v[0])),
                    p_diff=abs(u[1]-v[1])/v[1],P_gap=norm(u[2]-v[2])/(norm(u[2])+norm(v[2])))
        assert info['p_diff']<1e-7
    else:
        assert all(data[y][1]>data[x][1] for x,y in zip(points,points[1:]))
    assert info['err']<1e-7 and info['res']<1.1e-10
    return info
if __name__=='__main__':
    D=pd.DataFrame(map(run,range(8)))
    print(D.to_string())
    D.to_csv('edge.csv',index=False)
