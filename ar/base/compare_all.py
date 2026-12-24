from evaluate import *
from sparse import Vmat,reconstruct
def lean(q,p,k,kind,w,v,co):
    return J(reconstruct(umat(q)@w[:,:216*(2*k+1)]+Vmat(q,w,k,kind,co)@v[:,:216*(2*k+1)],k),p)
def make(q,p,k,kind,w,v,co):
    z=lean(q,p,k,kind,w,v,co).reshape(-1,9)
    n,x=np.array([roots(Iset,s.real)for s in z]).T
    b=q[::9].copy();b[:,0]=np.nan_to_num(x,nan=11.5)
    extra=lean(b,p,k,kind,w,v,co)
    r=[refine(Iset,h.real,u,e.real)for h,u,e in zip(z,x,extra)]
    return z,n,np.array(r)
out=Path('../scores')
def run():
    data=[];t=[];trace=[]
    co=np.load(d/'old.npz')['co']
    for ds,q in [('A',fresh),('B',prevq)]:
        for p in phases:
            ref,n0,r0=read(ds,q,p)
            for plan,k in [('K6',6),('path',3 if p==45 else 4),('K4',4),('K2',2)]:
                for kind in ('state','self'):
                    if k==6:
                        f=anskey('warm',p,'task',kind);w,v=f[:2];cpu=f[3]
                    else:
                        f=np.load(f'../sparse/k{k}_{p}.npz');w=f['w'];v=f[kind];cpu=float(f['cpu'+kind])
                    tic=clock()
                    z,n,r=make(q,p,k,kind,w,v,co)
                    infer=clock()-tic
                    if k==6:assert np.max(abs(z-pred(q,p,kind,f).reshape(-1,9)))<1e-13
                    t.append([ds,p,plan,kind,k,w.size+v.size,cpu,infer])
                    for i in range(len(n)//2):
                        ix=slice(i*2,i*2+2);e=(r[ix]-r0[ix])*1e3
                        dd=n[ix]-n0[ix]
                        data.append([ds,plan,kind,p,k,i,*n0[ix],*n[ix],int(np.maximum(0,-dd).sum()),int(np.maximum(0,dd).sum()),*r0[ix],*r[ix],*e,e[1]-e[0],ma(z[ix].real-ref[ix])*1e6,ma(np.diff(z[ix].real-ref[ix],axis=0))*1.e6])
                    for i in range(len(z)):
                        for j in range(9):
                            trace.append([ds,p,plan,kind,k,i,j,z[i,j].real,z[i,j].imag,ref[i,j]])
    a=pd.DataFrame(data,columns='ds plan aux phi K case n0 n1 est0 est1 miss false r0 r1 q0 q1 e0 e1 shift J dJ'.split())
    a.to_csv(out/'trunc_cases.csv',index=False)
    w=pd.DataFrame(t,columns='ds phi plan aux K scalars cpu infer'.split())
    w.to_csv(out/'trunc_cost.csv',index=False)
    tr=pd.DataFrame(trace,columns='ds phi plan aux K sweep index J imag ref'.split());tr.to_csv(out/'trace.csv',index=False)
    x=tr.pivot(index=['ds','phi','sweep','index','aux'],columns='plan',values='J')
    print('vs K6 x1e6',((x[['K2','K4','path']].subtract(x.K6,axis=0)).abs()*1e6).groupby(['ds','aux']).mean())
    s=[]
    for (ds,aux),y in a.groupby(['ds','aux']):
        joint=y[y.plan!='K2'].groupby(['case','phi'])['shift'].count()
        for plan,g in y.groupby('plan'):
            fold=w[(w.ds==ds)&(w.aux==aux)&(w.plan==plan)]
            j=g[[joint.loc[(i,p)]==3 for i,p in zip(g.case,g.phi)]]
            num=np.isfinite(g[['e0','e1']]).sum().sum()
            s.append([ds,plan,aux,g.miss.sum(),g.false.sum(),num,g['shift'].count(),ma(g[['e0','e1']]),ma(g['shift']),g.J.mean(),g.dJ.mean(),ma(j[['e0','e1']]),ma(j['shift']),j['shift'].count(),fold.scalars.sum(),fold.cpu.sum()+fold.infer.sum()+float(np.load(d/'old.npz')['cpu']),abs(g[['e0','e1']]).max().max()])
    h=pd.DataFrame(s,columns='ds plan aux miss false n pairs I shift J dJ matchedI matchedShift common params cpu worstI'.split())
    h.to_csv(out/'trunc.csv',index=False)
    print(h.round(5).to_string(index=False))
    print('est',a[['est0','est1']].max())
def matches():
    g=pd.read_csv(out/'cases.csv')
    q=[]
    g=g[g.folder=='guard']
    for ds,z in g.groupby('ds'):
        ok=z.groupby(['case','phi'])['shift'].transform('count')==6
        for (mode,aux),x in z[ok].groupby(['init','aux']):
            q.append([ds,mode,aux,len(x),ma(x[['e0','e1']]),ma(x['shift'])])
    m=pd.DataFrame(q,columns=['ds','init','aux','pairs','I','shift'])
    m.to_csv(out/'matched.csv',index=False);print(m.round(4).to_string(index=False))
    f=pd.read_csv(out/'singlecases.csv')
    print('14→18 sweep err');print(f[(f.folder=='guard')&(f.step>=14)].groupby(['ds','step','init'])[['J','err']].agg(ma))
if __name__=='__main__':run();matches()
