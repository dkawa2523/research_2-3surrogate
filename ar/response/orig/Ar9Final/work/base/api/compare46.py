from narrow46 import *
from score43 import project
from fresh46 import prepare as fsetup
from pathlib import Path
from itertools import product
def stats(y,r,lo,hi):
    return np.stack([np.maximum(0,np.maximum(lo-y,y-hi)),abs(y-r),np.maximum(abs(y-lo),abs(y-hi))],axis=-1)*1000
def gain(z,w,lo,hi):
    x=np.clip(np.stack([lo,hi,z,w]),lo,hi)
    g=(abs(z-x)-abs(w-x))*1e3
    return np.stack([g.min(axis=0),g.max(axis=0)],axis=-1)
def errfield(x,y):
    m=op('F').mesh
    den=lambda a:(m.v*a**2).sum((-3,-2,-1))
    return np.sqrt(den(x-y)/den(y))*100
def base():
    v=pd.read_csv('results/narrowX.csv')
    q=v[v.Xlab!=0].copy()
    assert q.root.notna().all()
    W=[]
    for method in ['f','z','simple','plus','field','linear','r','proxyf','proxyx','F','fine']:
        x=q[method].values;y=q.root.values;lo=q.lo.values;hi=q.hi.values
        z=stats(x,y,lo,hi)
        L= gain(q.f.values,x,lo,hi)
        W.append([method,len(z),sum(np.isfinite(x)),*np.nanmean(z,axis=0),np.nanmedian(z[:,1]),np.nanmax(z[:,1]),*np.nanmean(L,axis=0),sum(L[:,0]>0),sum(L[:,1]<0)])
    t=pd.DataFrame(W,columns='method n seen low mae high median worst reductionlo reductionhi wins losses'.split())
    t.to_csv('results/actual.csv',index=False)
    print(t.round(3).to_string(index=False))
    z=q.groupby('j').apply(lambda s:pd.Series(dict(n=len(s),**{m:np.mean(abs(s[m]-s.root))*1e3 for m in ['f','z','simple','plus','field','linear','r','fine']})),include_groups=False)
    z.to_csv('results/actual_by_shape.csv');print(z.round(2))
    y=np.load('ref/project.npy')
    out=[]
    for k in range(4):
        v=np.load(f'forecast/near{k}F12.npz')
        e=errfield(v['fields'].reshape(y[k].shape),y[k])
        for j,p,h in np.ndindex((8,2,4)):
            out.append([k,j,p,h,*e[j,p,h],v['E'].reshape(8,2,4,3)[j,p,h,0]])
    d=pd.DataFrame(out,columns='k j p h n P update'.split())
    d.to_csv('results/fields.csv',index=False)
    print(d.groupby('j')[['n','P','update']].mean().round(3));print(d[['n','P']].agg(['mean','max','median']))
    # Sum of geometric difference errors using the same shared sectors.
    tables=[]
    for typ,key in [('geometry',['k','s']),('medium',['j','s',q.k//2])]:
        for _,group in q.groupby(key):
            for a,b in combinations(group.itertuples(),2):
                for m in ['f','z','plus','field','r','fine']:
                    x=getattr(b,m)-getattr(a,m);v=b.root-a.root
                    tables.append([typ,a.j,b.j,a.k,b.k,a.s,m,x,v,*stats(x,v,b.lo-a.hi,b.hi-a.lo)])
    d=pd.DataFrame(tables,columns='type j1 j2 k1 k2 s method pred truth lo mae hi'.split())
    d.to_csv('results/effects.csv',index=False)
    print(d.groupby(['type','method'])[['lo','mae','hi']].mean().round(3))
def fresh():
    V=np.load('fresh/X.npy')
    U=np.load('fresh/F.npy')
    labs=np.array([label(contrast(x)) for x in V])
    stable=(labs==np.array([label(contrast(x)) for x in U]))
    t=pd.read_csv('fresh/brackets.csv')
    y=np.load('fresh/refstates.npy').reshape(2,-1,2,12,18,32)
    ds=[]
    for k in range(2):
        mid=t[t.k==k]
        ix=mid.j.to_numpy(),mid.s.to_numpy()
        lo,hi=mid.lo.to_numpy(),mid.hi.to_numpy();val=(lo+hi)*.5
        for m,grid,n,adj in [('near','F',12,False),('near','F',12,True),('near','Z',12,False),('near','X',8,False),('low','F',12,False),('low','F',12,True),('low','Z',12,False)]:
            v=np.load(f'fresh/{m}{k}{grid}{n}.npz')
            name=f'{m}{grid}{n}'+('adj' if adj else '')
            p=v['A' if adj else 'R'][ix]
            l=v['M' if adj else 'L']
            ref=q=roots(V[k],J)[ix]
            bad=l!=labs[k]
            p1=stats(p,val,lo,hi)
            de=np.abs(p-ref)*1000
            w=v['fields']
            proj=project(w,op('F').mesh) if grid!='F' else w
            field=errfield(proj,y[k]).mean(axis=0)
            C=v['cost'].item();D=v['total'].item() if adj else C
            ds.append([k,name,len(val),np.isfinite(p).sum(),bad.sum(),(bad&stable[k]).sum(),*np.nanmean(p1,axis=0),np.nanmax(p1[:,1]),np.nanmean(de),D,(C+D)/2,*field,np.max(v['E'])])
            mid=mid.assign(**{name:p})
        mid['ref4']=ref
        mid['F4']=roots(U[k],J)[ix];mid['root']=val;mid['stable']=stable[k][ix]
        mid.to_csv(f'fresh/detail{k}.csv',index=False)
    d=pd.DataFrame(ds,columns='k method n finite bad wrongstable low mae high worst four cpu share nerr perr update'.split())
    d.to_csv('fresh/metrics.csv',index=False)
    print('fresh strong',len(t),'stable',stable.sum(),'common',sum((stable&(labs!=0)).ravel()),'width',(t.hi-t.lo).max())
    print(d.round(3).to_string(index=False))
    v=pd.concat([pd.read_csv(f'fresh/detail{k}.csv') for k in range(2)])
    rows=[]
    for method in d.method.unique():
        y0=v[method].to_numpy();y1=v.nearF12adj.to_numpy();lo=v.lo.to_numpy();hi=v.hi.to_numpy()
        a=stats(y0,v.root.to_numpy(),lo,hi);b=gain(y0,y1,lo,hi)
        z=d[d.method==method]
        rows.append([method,len(a),np.isfinite(y0).sum(),z.bad.sum(),*np.nanmean(a,axis=0),np.nanmax(a[:,1]),*np.nanmean(b,axis=0),np.nanmean(abs(v[method]-v.ref4))*1000,z.cpu.max(),z.share.max()])
    s=pd.DataFrame(rows,columns='method n detected bad low mae high worst gainlo gainhi four cpu share'.split())
    print(s.round(3).to_string(index=False));s.to_csv('fresh/summary.csv',index=False)
if __name__=='__main__':
    if 'main' in sys.argv:base()
    if 'fresh' in sys.argv:fresh()
