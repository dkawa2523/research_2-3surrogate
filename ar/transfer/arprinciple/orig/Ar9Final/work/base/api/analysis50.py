from refine50 import *
from band49.predict import realroots
from scipy.stats import spearmanr
def read():
    a=pd.read_csv('rawb/nodes.csv').rename(columns={'residual':'res'}).query('k==13 and j in [2,3]')[columns]
    return pd.concat([a,pd.read_csv('ref/nodes.csv')],ignore_index=True)
def crossings(a):
    old=pd.read_csv('fineb/refroots.csv').query('k==13 and j in [2,3]')
    result=old.values.tolist();sources=[]
    for path in sorted(Path('ref').glob('root_*.csv')):
        x=pd.read_csv(path)
        k,j,m,s=map(int,path.stem.split('_')[1:])
        z=a.query('k==@k and j==@j and m==@m')
        assert len(z)==10 and (x.s==s).all()
        b=pd.concat([x[columns],z]).sort_values(['p','I'])
        assert b.it.min()>0 and not b.duplicated(['p','I']).any()
        v=b[ds].values.reshape(2,-1,9);I=b[b.p==0].I.values
        y=ct(v)[:,s];g=np.where(y[:-1]*y[1:]<0)[0]
        assert len(g)==1,(path,g)
        h=g[0]
        assert I[h+1]-I[h]<.000511
        result.append([k,j,s,m,I[h],I[h+1],y[h],y[h+1],len(g)])
        sources.append(x)
    roots=pd.DataFrame(result,columns=old.columns)
    roots['mid']=(roots.lo+roots.hi)/2
    roots['rad']=500*(roots.hi-roots.lo)
    roots.to_csv('res/brackets.csv',index=False)
    if sources:
        costs=[]
        for name,t in [('nodes',a[a.j.eq(4)|a.k.ne(13)]),('refine',pd.concat(sources))]:
            costs.append([name,len(t),(t.it<0).sum(),t.res.max(),t.cpu.sum()])
        print('costs',costs)
        pd.DataFrame(costs,columns='kind total unavailable max_res cpu'.split()).to_csv('res/costs.csv',index=False)
    return roots
def roots(d,y):
    l=np.log(amp)
    c=np.linalg.solve(np.vander(l,increasing=True),d*(y.mean(0)[:,8]/amp**2)[:,None])
    z=[np.exp(realroots(v,np.log(7),np.log(17))) for v in c.T]
    return np.array([t[0] if len(t)==1 else np.nan for t in z])
@lru_cache(None)
def saved(k,kind):
    return dict(np.load(f'pre/b{k}_{kind}.npz'))
@lru_cache(None)
def view(k,j,key):
    n=js.index(j)
    f=saved(k,'base10' if key=='m10' else 'all12')
    v=f[{'X':'post6','H':'post14','low':'low','m10':'low'}[key]][n]
    r=roots(ct(v),v)
    L,D=f['L'][n],f['D'][n]
    if L.max()<7. and (v>0).all() and (D>0).all():
        _,z=estimate_band(np.concatenate([v[:,:1],v],axis=1),L,D,'fold')
        return v,r,z[:,3],z[:,1],z[:,5]
    return v,r,*[np.full(8,np.nan) for i in range(3)]
def tabulate():
    a=read(); rr=crossings(a)
    parts=[];frows=[];fields=[]
    for k in ks:
        for j in js:
            d=a[(a.k==k)&(a.j==j)]
            if len(d)<20:continue
            b,c=[array(d[d.m==m]) for m in [6,14]]
            t,u=ct(b),ct(c)
            y,z=t[1:],u[1:]
            base=y*0
            tx,hx=lab(t[0],t[-1]),lab(u[0],u[-1])
            one,two=view(k,j,'X'),view(k,j,'H')
            rep1,rep2=view(13,j,'X'),view(13,j,'H')
            dx=ct(two[0])-ct(one[0]);db=ct(rep2[0])-ct(rep1[0])
            truth=z-y
            trans=roots(ct(one[0])+db,one[0])
            pref,ptar=roots(y,b[:,1:]),roots(z,c[:,1:])
            for name,vec in [('zero',base),('reuse',db),('local',dx)]:
                for q,s in np.ndindex(4,8):
                    frows.append([k,j,s,amp[q],name,truth[q,s],vec[q,s],abs(truth[q,s]-vec[q,s])])
            views={'raw':view(k,j,'low'),'m10':view(k,j,'m10'),'local':two,'X':one}
            for name,vv in views.items():
                v=vv[0]
                fields.append([k,j,name,np.mean(abs(ct(v)-z)),np.mean(abs(v[:,:,:8]/c[:,1:,:8]-1))*100,np.max(abs(ct(v)-z))])
            for s in range(8):
                row=dict(k=k,j=j,s=s,ok=np.isfinite(t[0,s]+u[0,s]),Xlabel=tx[s],Hlabel=hx[s],d7=u[0,s],d17=u[-1,s],d7X=t[0,s],d17X=t[-1,s],nrX=sum(t[1:,s]*t[:-1,s]<0),nrH=sum(u[1:,s]*u[:-1,s]<0))
                for name,(v,r,labels,d7,rf) in views.items():
                    row.update({name+'r':r[s],name+'lab':labels[s],name+'start':d7[s],name+'fold':rf[s]})
                row.update(reuse=1000*(rep2[1][s]-rep1[1][s]),representative_label=rep2[2][s],local=1000*(two[1][s]-one[1][s]),curve=1000*(trans[s]-one[1][s]),oracle=1000*(ptar[s]-pref[s]),href4=ptar[s])
                parts.append(row)
    r=pd.DataFrame(parts)
    for m,tag in [(6,'x'),(14,'h')]:
        q=rr[rr.m==m][['k','j','s','mid','rad']].rename(columns={'mid':tag,'rad':tag+'rad'})
        r=r.merge(q,on=['k','j','s'],how='left',validate='1:1')
    r.loc[~r.ok,['Xlabel','Hlabel']]=np.nan
    r['common']=r.ok & (r.Xlabel!=0)&(r.Xlabel==r.Hlabel)
    r['dy']=1000*(r.h-r.x);r['width']=r.hrad+r.xrad
    r['zero']=0.
    r.to_csv('res/all.csv',index=False)
    b=pd.DataFrame(frows,columns='k j s I rule delta pred err'.split())
    c=pd.DataFrame(fields,columns='k j rule d_mae p_mape d_max'.split())
    b.to_csv('res/fieldshift.csv',index=False);c.to_csv('res/fields.csv',index=False)
    return r,b,c
