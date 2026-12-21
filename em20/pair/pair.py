"""TE-indistinguishable pairs. Ratios are dimensionless, not percentages."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"run"))
from model import np,pd,norm,power,Pool
from observation import N,layout
from generate import truth
from spatial import current,solve_sigma
from solve import checks


def pair(i,kind):
    J,b,tags=layout(i)
    S=truth(i//8)[tags]
    z=np.indices(tags[2].shape)[2].ravel()
    g=np.ones_like(S[2])
    if kind=="reversed":
        g.fill(0.)
        active=np.indices(g.shape)
        active=(active[0]>0)&(active[1]>0)
        for mat in range(3,6):
            ids=np.flatnonzero((tags[2]==mat)&active)
            ids=ids[np.argsort(z[ids],kind="stable")]
            g.ravel()[ids]=-np.cos(np.pi*(np.arange(len(ids))+.5)/len(ids))
            ordered=g.ravel()[ids]
            assert np.max(np.abs(ordered+ordered[::-1]))<2e-15
    A=S.copy();B=S.copy()
    A[2]=2.5-1.5*g;B[2]=2.5+1.5*g
    return J,b,A,B


def deposit(z):
    # z-edge to cell, including 1/2 in phasor heating
    y=(z+np.roll(z,-1,0))*.5
    return (y+np.roll(y,-1,1))*.25


def diag(U,V,A,B):
    p,q=power(U,A),power(V,B)
    r,t=abs(U[2]),abs(V[2])
    a,b=A[2],B[2]
    u,v=deposit(a*r**2),deposit(b*t**2)
    dh=power(V[:2],B[:2])-power(U[:2],A[:2])
    material=deposit((b-a)*(r**2+t**2)/2)
    field=deposit((b+a)*(t**2-r**2)/2)
    dz=v-u;d=q-p
    assert norm(dz-material-field)<1.e-12*norm(d)
    assert norm(d-dh-dz)<1.e-12*norm(d)
    du=norm(V[2]-U[2]);dr=norm(t-r)
    assert abs(du**2-dr**2-2*np.sum(r*t-(U[2].conj()*V[2]).real))<1.e-12*du**2
    H=norm(p)+norm(q);Z=norm(u)+norm(v);E=norm(r)+norm(t)
    # effective volume of the two worlds viewed as disjoint blocks with common total scale
    l1share=(u.sum()+v.sum())/(p.sum()+q.sum())
    shrink=Z/H
    amp=dr/du
    square=norm(field)*E/(dr*Z)
    interference=norm(dz)/norm(field)
    transverse=norm(d)/norm(dz)
    rho_z=du/E;rho_p=norm(d)/H
    assert abs(shrink*amp*square*interference*transverse*rho_z-rho_p)<1.e-13
    def cosine(x,y):return np.vdot(x,y).real/(norm(x)*norm(y))
    def support(x):return (abs(x).sum()/norm(x))**2/x.size
    return dict(rho_e=norm(V-U)/(norm(U)+norm(V)),rho_z=rho_z,rho_p=rho_p,rho_pz=norm(dz)/Z,
                rho_abs_z=dr/E,share=shrink,amp=amp,square=square,interference=interference,
                transverse=transverse,phase2=1-amp**2,share_l1=l1share,concentration=shrink/l1share,
                mat_norm=norm(material)/H,field_norm=norm(field)/H,z_norm=norm(dz)/H,h_norm=norm(dh)/H,
                cos_mat_field=cosine(material,field),cos_z_h=cosine(dz,dh),
                h_contrib=np.vdot(dh,d).real/norm(d)**2,eta=norm(dz)/(norm(field)+norm(material)),
                v_p=.5*(support(p)+support(q)),v_z=.5*(support(u)+support(v)),v_diff=support(d))


def job(data):
    i,kind=data
    J,b,A,B=pair(i,kind)
    F=current(N,J,b)
    U,_=solve_sigma(F,A,1e-9);V,_=solve_sigma(F,B,1e-9)
    residual=max(checks(N,J,b,X,S)['res'] for X,S in ((U,A),(V,B)))
    assert residual<1.1e-9
    return dict(i=i,c=i//8,kind=kind,residual=residual,**diag(U,V,A,B))


if __name__=="__main__":
    with Pool(3) as pool:
        rows=pool.map(job,[(i,k) for k in ('uniform','reversed') for i in range(96)])
    data=pd.DataFrame(rows)
    data.to_csv("pair.csv",index=False)
    m=data.groupby('kind')
    print(m.mean().T)
    v=['rho_z','rho_p','share','amp','square','interference','transverse','share_l1','concentration']
    print('Geometric mean',np.exp(np.log(data[v]).groupby(data.kind).mean()).T)
    print(m[['rho_z','rho_p','cos_mat_field','interference','share','h_contrib','residual']].agg(['min','max']).T)
