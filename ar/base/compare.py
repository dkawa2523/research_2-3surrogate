from audit_doe import *
def analyze():
    a=pd.read_csv(Sdir/'cases.csv')
    r=pd.read_csv(Sdir/'reference.csv');b=[];look=[]
    controls=['state_old','state_rotate','state_D','state_D9']
    for ds in ['new','old']:
        # Include the lower-dimensional angular option as a separate secondary trial.
        q=fresh if ds=='new' else prevq
        for p in phases:
            rr,ref=read_true(q,p,ds)
            for k in ('old','D'):
                f=np.load(f'../band/{ds}_{k}_{p}.npz');z=f['refined'];n=f['count'];y=f['J']
                for i in range(len(rr)//2):
                    j=2*i;idx=slice(j,j+2);x=np.array([w[10]for w in rr[idx]])
                    e=(z[idx]-x)*1.e3
                    diff=n[idx]-[w[8]for w in rr[idx]]
                    b.append([ds,'band_'+k,p,i,*e,e[1]-e[0],max(0,-diff[0])+max(0,-diff[1]),max(0,diff[0])+max(0,diff[1]),1.e6*mae((y[idx]-ref[idx]).real),float(f['cpu']),*x,*z[idx]])
        w=r[r.ds==ds]
        z=w.refined.values-w.rough.values
        print('refinement',ds,mae(z)*1000,mae(z[1::2]-z[::2])*1000)
    b=pd.DataFrame(b,columns='ds method phi case e0 e1 delta_error miss false J_u total r0 r1 z0 z1'.split())
    b.to_csv(Sdir/'band_cases.csv',index=False)
    both=pd.concat((a,b),ignore_index=True)
    for ds in ['new','old']:
        t=both[both.ds==ds].copy()
        for methods,name in [(controls,'primary'),(controls+['legacy_old'],'primary_legacy'),(['state_old','state_D','legacy_old','legacy_D','band_D','band_old'],'angular'),(list(t.method.unique()),'all')]:
            z=t[t.method.isin(methods)].copy()
            keep=z.groupby(['phi','case']).delta_error.transform('count')==len(methods)
            for method in methods:
                x=z[z.method==method];y=z[keep&(z.method==method)]
                reg=x.e0.notna()&x.e1.notna()
                look.append([ds,name,method,x.miss.sum(),x.false.sum(),len(y),mae(y[['e0','e1']]),mae(y.delta_error),mae(x[['e0','e1']]),mae(x.delta_error),reg.sum(),mae(x.J_u),x.total.mean()])
        print(ds,'sign errors')
        print(t[(t.miss+t.false)>0].groupby(['phi','case']).method.apply(lambda x:' '.join(x)).to_string())
    g=pd.DataFrame(look,columns='ds group method miss false common I D rawI rawD pairs J_u secondary_cost'.split())
    g.to_csv(Sdir/'matched.csv',index=False)
    print(g[g.group=='all'].round(4).to_string(index=False))
    # Stability when removing each independent geometry in turn, on primary common pairs
    out=[]
    for ds in ('new','old'):
        x=a[(a.ds==ds)&(a.method.isin(controls))].copy()
        x['cluster']=x.case if ds=='new' else x.case.map(lambda v:0 if v<4 else 1 if v<8 else v-6)
        ok=x.groupby(['phi','case']).delta_error.transform('count')==len(controls)
        for skip in [-1,*sorted(x.cluster.unique())]:
            for mm in controls:
                v=x[(x.cluster!=skip)&(x.method==mm)];y=x[ok&(x.cluster!=skip)&(x.method==mm)]
                out.append([ds,skip,mm,v.miss.sum()+v.false.sum(),len(y),mae(y[['e0','e1']]),mae(y.delta_error)])
    w=pd.DataFrame(out,columns='ds omit method mistakes common I delta'.split());w.to_csv(Sdir/'omit.csv',index=False)
    print('primary',w[w.omit==-1].round(4).to_string(index=False))
def qc():
    s=[]
    for m,k in variants:
        for p in phases:
            f=coeffs(m,k,p)
            q=prevq.reshape(10,2,9,6)
            v=forecast(q[0,0],m,p,f,True)
            assert np.allclose(forecast(q[0,0],m,p,f),J(v.reshape(9,-1),p),atol=1e-12)
            logs=f['logs']
            s.append([m+'_'+k,p,*f['cost'],*logs[13,-2:],*f.get('cond',[np.nan,np.nan]),f['wu'].size+f['v'].size])
    t=pd.DataFrame(s,columns='method phi design c2 train projected raw condU condV n3D'.split())
    t.to_csv(Sdir/'work.csv',index=False)
    print(t.groupby('method')[['c2','train','projected','raw','condU']].mean().round(6))
    print('rank',t.n3D.unique())
if __name__=='__main__':analyze();qc()
