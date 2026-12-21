"""Mixed currents on 8 existing geometries. Diagnostic two-world lower bounds only."""
from observation import N,np,pd,norm,layout,power
from solve import checks
from mix21_profile import forecast
from screen import div
import spatial
from multiprocessing import Pool

steps=(0.,1/1024,1/256,1/64,1/16,1/4,1.)
def cross(H,V,S):
    c=0.
    for k in range(3):
        a=H[k].conj()*V[k]*S[k]
        for j in range(3):
            if k!=j:a=(a+np.roll(a,-1,axis=j))/2
        c=c+a
    return c

def measures(x):
    return np.array([norm(x), x.sum(),x[:,:,:N//2].sum(),x[:N//2].sum(),norm(x.sum((0,1)))])

def run(i):
    J,b,L=layout(i)
    F=spatial.current(N,J,b)
    G=F[[2,1,0]].swapaxes(1,3).copy()
    assert abs(norm(G)/norm(F)-1)<1.e-14
    for f in F,G: assert norm(div(f))/(N*norm(f))<1.e-13
    D0=np.array([0.,4.85,5.85])[L[:2]]
    profiles,maps=forecast(F,G,D0)
    rows=[];audit=[]
    for eta in steps:
        worlds=[]
        for s in (1,-1):
            S=np.full(F.shape,1.15)
            S[:2]+=eta*D0
            S[2]=2.5+1.5*s*np.sin(2*np.pi*(np.arange(N)+.5)/N+.24)
            def ref(f):
                e,_=spatial.solve_sigma(f,S,tol=1.e-11)
                r=checks(N,f,b,e,S)
                assert r['res']<1.1e-11
                return e,r
            h,rh=ref(F);v,rv=ref(G)
            p=power(h,S);q=power(v,S);c=cross(h,v,S)
            res=max(rh['res'],rv['res']); bal=max(rh['balance'],rv['balance'])
            test=np.nan
            if eta==.25:
                a=.25j
                e,r=ref(F+a*G)
                test=norm(e-h-a*v)/norm(e)
                res=max(res,r['res']); bal=max(bal,r['balance'])
                assert test<1e-9
            audit.append(dict(i=i,eta=eta,sign=s,res=res,balance=bal,linear=test,
                        real_source=i%4!=3,Ez0=norm(h[2])/norm(h),
                        cross_re=c.real.sum()/(p.sum()+q.sum()),
                        cross_im=c.imag.sum()/(p.sum()+q.sum())))
            worlds.append((h,v,S,p,q,c))
        for d in steps:
            for phi in ((0,.5,1) if d else (0,)):
                a=d*{0:1,.5:1j,1:-1}[phi]
                z=[];out=[];inter=[];shape=[];omit=[]
                for h,v,S,p,q,c in worlds:
                    u=h+a*v;w=(a*c).real
                    y=p+d*d*q+w
                    if eta==.25 and d==.25:assert norm(power(u,S)-y)<1.e-12*norm(y)
                    z.append(u[2]);out.append(y);inter.append(w);shape.append(y/y.sum())
                    omit.append(abs(measures(w))/measures(y))
                D=out[0]-out[1];U=inter[0]-inter[1]
                w=measures(out[0])+measures(out[1])
                gap=abs(measures(D))/w;igap=abs(measures(U))/w
                r=dict(i=i,real_source=i%4!=3,eta=eta,delta=d,phi_pi=phi,
                    Z=norm(z[0]-z[1])/(norm(z[0])+norm(z[1])) if eta+d>0 else np.nan,
                    P_fixed=norm(shape[0]-shape[1])/(norm(shape[0])+norm(shape[1])),
                    abs_Z=norm(z[0]-z[1]),abs_P=norm(D),signed_total=D.sum(),
                    cross_total=U.sum(),abs_cross_map=norm(U),abs_cross_profile=norm(U.sum((0,1))),abs_profile=norm(D.sum((0,1))))
                for j,k in enumerate(('P','total','half','left','profile')):
                    r[k]=gap[j];r['cross_'+k+'_norm']=igap[j]
                    for sim,sign in zip(omit,('pos','neg')):r['omit_'+k+'_'+sign]=sim[j]
                for label,predictions,refvals in [('z',profiles,[o.sum((0,1)) for o in out]),('map',maps,out)]:
                    y0,h1,v1=predictions
                    y1=y0+eta*h1+(a*v1).real
                    for j,pred in enumerate((y0,y1)):
                        r[f'err_{label}{j}']=np.mean([norm(pred-u)/norm(u) for u in refvals])
                    r[f'min_{label}']=y1.min()
                rows.append(r)
    return rows,audit
if __name__=='__main__':
    with Pool(2) as pool: out=pool.map(run,range(440,448))
    d=pd.DataFrame([r for rows,a in out for r in rows])
    a=pd.DataFrame([r for rows,a in out for r in a])
    d.to_csv('mix21.csv',index=False);a.to_csv('mix21_audit.csv',index=False)
    print(len(d),len(a)*2+a.linear.count(),a[['res','balance','linear']].max())
    print(d.query('eta==delta and phi_pi==0').groupby('eta')[['Z','P','total','half','P_fixed']].mean()*100)
    print(d.query('eta==0 and phi_pi==0').groupby('delta')[['Z','P','total','half','P_fixed']].mean()*100)
