from exam import *
Sdir=Path('../scores')
def read_true(q,p,ds):
    rows=[];curves=[]
    for i,g in enumerate(q.reshape(-1,9,6)):
        v=np.load((raw/f'v{p}_{i}.npz') if ds=='new' else Path(f'../archive/r{p}_{i}.npz'))
        assert np.allclose(v['points'][:9],g)
        z=v['diag']
        rows.append([ds,p,i,*g[0,1:],int(v['count']),float(v['root']),float(v['refined']),len(z),v['cpu'].sum(),z[:,1:6].max(),z[:,7].max()])
        curves.append(v['J'][:9])
    return rows,np.array(curves)
def mae(x):
    x=np.asarray(x);return np.nanmean(abs(x)) if np.isfinite(x).any() else np.nan
def mx(x):
    x=np.asarray(x);return np.nanmax(abs(x)) if np.isfinite(x).any() else np.nan
def summary(t,h,ph,tag):
    e=t[t.isincommon] if tag=='common' else t
    ae=e[['e0','e1']].values;de=e.delta_error
    k=t.method.iloc[0]
    n=t.miss.sum()+t.false.sum()
    return [t.ds.iloc[0],k,ph,tag,int(t.miss.sum()),int(t.false.sum()),np.isfinite(ae).sum(),de.count(),mae(ae),mae(de),mx(ae),mx(de),mae(t.rough_delta),t.J_u.mean(),t.dJ_u.mean(),t.fails.mean(),h.total.mean(),h.infer.mean(),int(n==0 and mae(ae)<=150 and mae(de)<=6),int(n==0 and mae(ae)<=100 and mae(de)<=4)]
def run(arch=False):
    r=[];cst=[];rec=[]
    variants1=variants if not arch else [(m,k)for m,k in variants if k=='old' or all((A/f'{m}_{k}_{p}.npz').exists()for p in phases)]
    for ds,q in ([('old',prevq)] if arch else [('new',fresh),('old',prevq)]):
        for p in phases:
            rr,y=read_true(q,p,ds)
            rec.extend(rr);nt=np.array([w[8]for w in rr]);x0=np.array([w[9]for w in rr]);x=np.array([w[10]for w in rr])
            for m,k in variants1:
                key=m+'_'+k
                fn=Bdir/f'{ds}_{m}_{k}_{p}.npz'
                if not arch:v=np.load(fn);cost=v['cost']
                else:
                    f=coeffs(m,k,p);v=evaluate(q,m,p,f);cost=f['cost']
                n,z0,z,yh=v['count'],v['root'],v['refined'],v['J']
                cpu=float(v['qcpu']);cst.append([ds,key,p,*cost,cpu,sum(cost)+cpu])
                for j in range(len(q)//18):
                    s=slice(2*j,2*j+2)
                    miss=int(np.maximum(nt[s]-n[s],0).sum());false=int(np.maximum(n[s]-nt[s],0).sum())
                    err=(z[s]-x[s])*1000
                    ds0=np.diff(x[s])[0]*1000;ds1=np.diff(z[s])[0]*1000
                    r.append([ds,key,p,j,miss,false,int(miss+false>0),*nt[s],*n[s],*x[s],*z[s],*err,ds0,ds1,ds1-ds0,1000*np.diff(z0[s]-x0[s])[0],1e6*mae(yh[s].real-y[s].real),1e6*mae(np.diff(yh[s].real-y[s].real,axis=0))])
    df=pd.DataFrame(r,columns='ds method phi case miss false fails n0 n1 phat0 phat1 r0 r1 z0 z1 e0 e1 shift predicted delta_error rough_delta J_u dJ_u'.split())
    df['isincommon']=df.groupby(['ds','phi','case']).delta_error.transform('count')==len(variants1)
    c=pd.DataFrame(cst,columns='ds method phi design axis training infer total'.split())
    t=pd.DataFrame(rec,columns='ds phi curve H P a D S count rough refined solves cpu res power'.split())
    table=[]
    for (ds,k),f in df.groupby(['ds','method'],sort=False):
        for p in [-1,*phases]:
            fg=f if p<0 else f[f.phi==p]
            z=c[(c.method==k)&(c.ds==ds)]
            if p>=0:z=z[z.phi==p]
            for m in ['available','common']:table.append(summary(fg,z,p,m))
    a=pd.DataFrame(table,columns='ds method phi subset miss false roots pairs I delta worstI worstD unrefined J_u dJ_u failure_rate cpu infer std strict'.split())
    for name,g in zip(['cases','cost','reference','summary'],[df,c,t,a]):
        g.to_csv(Sdir/(('preview_' if arch else '')+name+'.csv'),index=False)
    print(a[(a.phi==-1)&(a.subset=='available')].round(4).to_string(index=False))
    print(a[(a.phi==-1)&(a.subset=='common')][['ds','method','pairs','I','delta']].round(4).to_string(index=False))
    print(t.groupby('ds')[['count','solves','cpu']].sum())
    print(t.groupby('ds')[['res','power']].max())
    print(t.groupby(['ds','phi'])['count'].sum())
if __name__=='__main__':run(len(sys.argv)>1)
