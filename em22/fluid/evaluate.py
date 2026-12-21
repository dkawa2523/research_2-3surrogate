"""Independent physical-space r/theta discretization for the target, diagnostic only."""
from transfer import *
from scipy.sparse import diags, kron, eye
from scipy.sparse.linalg import spsolve
for line in Path('frozen.sha').read_text().splitlines():
    digest,f=line.split()
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest
pred=pd.read_csv('prediction.csv',float_precision='round_trip')
bag=dict(np.load('prediction.npz'))
def reference(n,nt,c,v,shape):
    h,r,q,g,modes=layout(n,nt,shape)
    dr=diags([-(r[1:]-h/2)/r[1:],np.full(n,2.),-(r[:-1]+h/2)/r[:-1]],[-1,0,1])/h**2
    dth=diags([[-1.],-np.ones(nt-1),np.full(nt,2.),-np.ones(nt-1),[-1.]],
                 [1-nt,-1,0,1,nt-1])/(2*np.pi/nt)**2
    a,b=material(n,c,v)
    D=(b*g)[:,None]*sum(vec for m,vec in modes)
    A=kron(dr+diags(a),eye(nt))+kron(diags(1/r**2),dth)
    return q,A.tocsr(),D

def evaluate(family):
    first=family.iloc[0]
    n,nt=first.n,first.nt
    q,A,D=reference(n,nt,first.profile,first.v,first['shape'])
    half=np.cos(q)>0
    flux=lambda U:integrate(U,n,nt)
    norm=lambda U:np.sqrt(flux(U**2))
    vec=np.ones(n*nt)
    raw=spsolve(A,vec).reshape(n,nt)
    q0=flux(raw)
    z=[]
    for eta in etas:
        L=A+diags(eta*D.ravel())
        x=spsolve(L,vec)
        residual=np.linalg.norm(L@x-vec)/np.sqrt(len(x))
        assert residual<1e-10
        u=x.reshape(n,nt);Q=flux(u)
        g=q0/Q
        # Work identity using the exact response increment divided by eta.
        diff=u-raw
        closure=abs(Q-q0+eta*flux(D*raw**2)+eta*flux(D*raw*diff))/q0
        assert closure<1e-10
        for row in family.itertuples(index=False):
            b=bag[row.code+'base'][:,None]
            u1=bag[row.code]
            pred=b+eta*u1
            Qp=row.q0+eta*row.q1+eta*eta*row.q2
            pure=row.shape not in ['mix','offset']
            start=row.q0+eta*row.q1;scale=eta*eta*row.q2
            lo=start+scale/(1 if pure else 1+eta*row.bound)
            hi=start+scale/(1-(eta*row.bound)**(2 if pure else 1))
            if row.refine==1:assert lo-1e-10*q0<=Q<=hi+1e-10*q0
            z.append(dict(n=n,nt=nt,profile=row.profile,v=row.v,shape=row.shape,refine=row.refine,
               eta=eta,q0=q0,Q=Q,g=g,whole=abs(Q/q0-1),pressure=abs(g-1),local=norm(u-raw)/norm(u),
               azavg=norm(u.mean(1,keepdims=True)-raw)/norm(raw),half=abs(2*flux(u[:,half])/q0-1),
               half_ratio=abs(2*flux(u[:,half])/Q-1),fixedQ=abs(flux(g*u)/q0-1),
               velocity_error=norm(pred-u)/norm(u),flow_error=abs(Qp/Q-1),pressure_error=abs((row.q0/Qp)/g-1),
               q2=row.q2,bound_lo=lo,bound_hi=hi,closure=closure,residual=residual,datum=abs(row.q0/q0-1)))
    return z
if __name__=='__main__':
    records=[]
    for _,group in pred.groupby(['n','nt','profile','v','shape'],sort=False):
        records.extend(evaluate(group))
    ans=pd.DataFrame(records);ans.to_csv('out.csv',index=False)
    print(len(ans),ans[['fixedQ','residual','closure']].max())
