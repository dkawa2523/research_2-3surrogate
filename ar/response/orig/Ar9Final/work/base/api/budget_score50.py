from analysis50 import *
def compress(a):
    q=pd.concat([pd.read_csv('proj50/'+n+'.csv') for n in ['roots','ntroots']])
    key=['k','j','s','typ']
    z=q[q.em=='H'].merge(q[q.em=='X'],on=key,suffixes=('H','X'))
    merged=[]
    for name,y in z.groupby('typ'):
        h=a[(a.k.isin([17,18,21,24]))&a.ok].drop(columns=['nrX','nrH']).merge(y,on=['k','j','s'],how='left')
        h['typ']=name
        h['chosen']=(h.labelH==h.Hlabel)&(h.Hlabel!=0)
        h['unique']=(h.nrH==1)&(h.nrX==1)
        h['er']=abs(h.h-h.rootH)*1000
        h['ed']=abs(h.dy-1000*(h.rootH-h.rootX))
        merged.append(h)
    t=pd.concat(merged)
    t.to_csv('res/projection_cases.csv',index=False)
    stats=[]
    for name,y in t.groupby('typ'):
        keep=y.chosen&(y.nrH==1)
        e=y[y.common&y.unique]
        stats.append([name,len(y),y.labelH.count(),sum(y.Hlabel!=0),y.chosen.sum(),keep.sum(),y.er[keep].mean(),sum(keep&(y.er+y.hrad<=20)),len(e),e.ed.mean(),e.ed.max()])
    q=pd.DataFrame(stats,columns='typ n responded strong detected unique absmae safe pairs shift_maxmean worst'.replace('shift_maxmean','shiftmae').split())
    q.to_csv('res/compress.csv',index=False);print(q.round(3).to_string(index=False))
def readcheap(k,order,med):
    return dict(np.load('cheap/%d/b%d_%s10.npz'%(order,k,'post' if k==med and order==6 else 'base')))
def normed(v):return v/v.mean(axis=0)[...,8,None]
def study(a):
    t=pd.read_csv('cheap/cpu.csv')
    assert len(t)==20
    med=int(t.med.iloc[0]);rep=readcheap(med,6,med)
    rows=[];fields=[]
    ref=read()
    timing=[]
    for rule in ['6','10','share']:
        cost=0.
        for k in ks[1:]:
            f=readcheap(k,10 if rule=='10' else 6,med)
            for i,j in enumerate(js):
                d=ref[(ref.k==k)&(ref.j==j)&(ref.m==14)]
                v=array(d)[:,1:]
                tic=process_time()
                u=f['low'][i].copy()
                if rule=='share':
                    u+=u.mean(0)[...,8,None]*(normed(rep['post14'][i])-normed(rep['low'][i]))
                L,D=f['L'][i],f['D'][i]
                assert np.isfinite(u).all() and u.min()>0
                r=roots(ct(u),u)
                if max(L)<7:
                    _,z=estimate_band(np.concatenate([u[:,:1],u],axis=1),L,D,'fold')
                    lab=z[:,3]
                else:lab=np.full(8,np.nan)
                cost+=process_time()-tic
                fields.append([rule,k,j,np.mean(abs(ct(u)-ct(v))),np.mean(abs(u[:,:,:8]/v[:,:,:8]-1))*100])
                for s in range(8):rows.append([rule,k,j,s,r[s],lab[s]])
        if Path("cheap/originaltime.csv").exists():cost=float(pd.read_csv("cheap/originaltime.csv",dtype={"rule":str},float_precision="round_trip").query("rule==@rule").iloc[0]["output"])
        tm=t[t.order==(10 if rule=='10' else 6)].cpu.sum()+cost+(t['diag'].iloc[0] if rule!='10' else 0)
        timing.append([rule,tm,cost])
    f=pd.DataFrame(fields,columns='rule k j d_mae p_mape'.split())
    f.to_csv('res/cheap_fields.csv',index=False)
    out=pd.DataFrame(rows,columns='rule k j s pred label'.split()).merge(a,on=['k','j','s'])
    out['hit']=(out.Hlabel==out.label)&(out.label!=0)&out.ok
    out['extra']=(out.Hlabel!=out.label)&(out.label!=0)&out.ok
    out['err']=1000*abs(out.pred-out.h)
    out['safe']=out.hit&(out.err+out.hrad<=20)
    out.to_csv('res/cheap_cases.csv',index=False)
    results=[]
    for rule,tm,cost in timing:
        for label,sub in [('all',js),('old',[2,3]),('new',[4])]:
            g=out[(out.rule==rule)&out.j.isin(sub)&out.ok];m=f[(f.rule==rule)&f.j.isin(sub)]
            e=g[g.hit].err
            results.append([rule,label,tm,cost,len(g),sum(g.Hlabel!=0),g.hit.sum(),g.extra.sum(),e.count(),e.mean(),e.max(),g.safe.sum(),m.d_mae.mean(),m.p_mape.mean()])
    r=pd.DataFrame(results,columns='rule group cpu output n strong hit extra unique mae worst safe d_mae p_mape'.split())
    r.to_csv('res/budget.csv',index=False)
    print(r.round(4).to_string(index=False))
if __name__=='__main__':
    a=pd.read_csv('res/all.csv')
    compress(a);study(a)
