"""Matched-case comparisons and controls. No forward solves."""
from audit_doe import *
plans=('old','D','small','tiltD','rotate','D9')
def study():
    a=pd.read_csv(Sdir/'cases.csv');r=pd.read_csv(Sdir/'reference.csv')
    members=[]
    for ds in ['new','old']:
        for key in plans:
            folder=Path('../band' if key in ('old','D') else '../supp')
            cost_2d=np.load(d/('old.npz' if key=='small' else key+'.npz'))
            for p in phases:
                f=np.load(folder/f'{ds}_{key}_{p}.npz');w=np.load(folder/f'w{key}{p}.npz')
                cp=float(f['cpu'])-2/3*(float(cost_2d['cpu'])+float(cost_2d['choose']))
                n=f['count'];y=f['refined']
                assert n.max()<=1
                b=r[(r.ds==ds)&(r.phi==p)].sort_values('curve')
                t=b['count'].to_numpy();x=b.refined.to_numpy()
                for j in range(len(n)//2):
                    s=slice(2*j,2*j+2);e=(y[s]-x[s])*1e3
                    members.append([ds,'band_'+key,p,j,int(np.maximum(0,t[s]-n[s]).sum()),int(np.maximum(0,n[s]-t[s]).sum()),*e,e[1]-e[0],*(y[s]),cp,w['w'].size+w['v'].size,float(w['logs'][13,4])])
    h=pd.DataFrame(members,columns='ds method phi case miss false e0 e1 delta_error z0 z1 cpu n3d raw'.split())
    h.to_csv(Sdir/'supp_details.csv',index=False)
    combined=pd.concat([a,h],ignore_index=True)
    f=[]
    for ds in ('new','old'):
        q=combined[combined.ds==ds]
        ok=q.groupby(['case','phi']).delta_error.transform('count')==q.method.nunique()
        for key,m in q.groupby('method'):
            v=q[ok&(q.method==key)];w=m.drop_duplicates('phi')
            f.append([ds,key,m.miss.sum(),m.false.sum(),int(np.isfinite(m[['e0','e1']]).sum().sum()),m.delta_error.count(),mae(m[['e0','e1']]),mae(m.delta_error),len(v),mae(v[['e0','e1']]),mae(v.delta_error),w.cpu.sum(min_count=1),w.n3d.mean(),w.raw.mean(),mx(m[['e0','e1']]),mx(m.delta_error)])
    out=pd.DataFrame(f,columns='ds method miss false roots pairs I shift common cI cshift cpu n3D residual maxI maxShift'.split())
    out.to_csv(Sdir/'supp_results.csv',index=False)
    print(out[out.method.str.contains('band|legacy_old')].round(4).to_string(index=False))
    z=q=None
    loo=[]
    for ds in ('new','old'):
        q=combined[combined.ds==ds]
        for group,methods in [('state',['state_old','state_D','state_D9','state_tiltD','state_rotate','state_flip','state_half','state_star']),('band',['band_old','band_D','band_D9','band_tiltD','band_rotate'])]:
            b=q[q.method.isin(methods)].copy()
            b['cluster']=b.case if ds=='new' else b.case.map(lambda v:0 if v<4 else 1 if v<8 else v-6)
            match=b.groupby(['phi','case']).delta_error.transform('count')==len(methods)
            for skip in [-1,*sorted(b.cluster.unique())]:
                for key in methods:
                    u=b[(b.cluster!=skip)&match&(b.method==key)]
                    loo.append([ds,group,key,skip,len(u),mae(u[['e0','e1']]),mae(u.delta_error)])
    z=pd.DataFrame(loo,columns='ds class method exclude common I delta'.split())
    z.to_csv(Sdir/'leaveout.csv',index=False)
    for group in ['state','band']:
        s=z[(z.ds=='new')&(z['class']==group)]
        for m in ['I','delta']:
            y=s.pivot(index='exclude',columns='method',values=m)
            y=y.subtract(y[group+'_old'],axis=0)
            print(group,m,pd.DataFrame({'change':y.loc[-1],'min':y.iloc[1:].min(),'max':y.iloc[1:].max(),'wins':(y.iloc[1:]<0).sum()}).round(4))
if __name__=='__main__':study()
