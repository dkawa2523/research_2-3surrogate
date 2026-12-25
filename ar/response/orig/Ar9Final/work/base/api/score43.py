from targets import *
def preds():
    for meth in ['old','single','two','onefit','inner','outer','constant','nominal','prior','coarseL','coarseC']:
        pv=[];C=[];updates=[];F=[]
        for i in range(4):
            if meth.startswith('coarse'):
                a=np.load(f'coarse_{meth[-1]}{i}.npz')
                pv.append(a['D'][None]);C.append(a['cost'].sum());updates.append(np.zeros(72));F.append(a['fields'])
            else:
                a=np.load(f'pred/{i}_old_0.npz' if meth=='prior' else f'pred/{i}_{meth}_12.npz')
                pv.append(a['D']);C.append(a['cost'].sum());updates.append(a['rms']);F.append(a['fields'])
        for j,d in enumerate(np.stack(pv,axis=1)):
            yield (meth+str(j) if meth=='prior' else meth),d,np.array(C),np.array(updates),np.array(F)
def proj(n,N,rad=False):
    a=np.linspace(0,1,n+1)**(2 if rad else 1)
    b=np.linspace(0,1,N+1)**(2 if rad else 1)
    return np.maximum(0.,np.minimum(a[1:,None],b[None,1:])-np.maximum(a[:-1,None],b[None,:-1]))/np.diff(a)[:,None]
def project(arr,m):
    return np.einsum('iz,jr,kt,...zrt->...ijk',proj(m.nz,arr.shape[-3]),proj(m.nr,arr.shape[-2],True),proj(m.nt,arr.shape[-1]),arr,optimize=True)
def fieldscore(F):
    if F.size==0:return [np.nan]*4
    m=Mesh(18,12,32);ref=project(np.load('fieldsX.npy').reshape(4,72,2,15,22,40),m)
    if F.shape[-1]!=m.nt:F=project(F,m)
    norm2=lambda x:(m.v*x*x).sum((-3,-2,-1))
    r=np.sqrt(norm2(ref-F)/norm2(ref))*100
    return [*np.mean(r,axis=(0,1)),*np.max(r,axis=(0,1))]
def consensus():
    F,X=[np.load('ref'+g+'.npz')['D'] for g in 'FX']
    E=label(X);st=E==label(F)
    return F,X,E,st
def abstain(P,Q,E,stable):
    p=P[...,::2]; e=abs(Q[...,::2]-p)
    pos=lambda y:np.minimum(y[...,0]-2,-y[...,1]-2)
    z=np.maximum(pos(p),pos(-p))
    locked=((np.minimum(p[...,0]-e[...,0],-p[...,1]-e[...,1])>=2)|(np.minimum(-p[...,0]-e[...,0],p[...,1]-e[...,1])>=2)|
      ((np.minimum(p[...,0]+e[...,0],-p[...,1]+e[...,1])<2)&(np.minimum(-p[...,0]+e[...,0],p[...,1]+e[...,1])<2)))
    keep=locked&stable
    u=np.flatnonzero(stable)
    sel=np.zeros_like(stable)
    sel.ravel()[u[np.argsort(-abs(z.ravel()[u]),kind='stable')[:keep.sum()]]]=True
    for key,w in zip(['all','order','margin'],[stable,keep,sel]):
        print(key,w.sum(),(w&(label(P)!=E)).sum(),'positives',((label(P)!=0)&w).sum(),'TP',((label(P)==E)&(E!=0)&w).sum())
def main():
    F,X,E,S=consensus()
    print('consensus',S.sum((1,2)),(S&(E!=0)).sum((1,2)))
    ix=[np.full_like(E,np.nan) for _ in range(2)]
    tab=pd.read_csv('brackets.csv')
    for r in tab.itertuples():
        for a,b in zip(ix,[r.lo,r.hi]):a[r.i,r.j,r.s]=b
    L,H=ix;M=.5*(L+H);valid=np.isfinite(M)
    assert np.array_equal(valid,(E!=0)&S) and np.nanmax(H-L)<=.125 and (tab.flo*tab.fhi<=0).all()
    result=[];changes=[];sub=[];ps={}
    def compare(name,D):
        for i in [0,2]:
            use=S[i]&S[i+1];real=E[i]!=E[i+1];pred=label(D[i])!=label(D[i+1])
            signed=(np.sign(F[i:i+2,...,1])==np.sign(X[i:i+2,...,1])).all(0)
            a=signed&(X[i,...,1]*X[i+1,...,1]<0)
            b=signed&(D[i,...,1]*D[i+1,...,1]<0)
            gap=M[i]-M[i+1];sep=(L[i]>H[i+1])|(L[i+1]>H[i])
            G=roots(D[i:i+2]); G[np.sign(D[i:i+2,...,0])!=E[i:i+2]]=np.nan
            r=G[0]-G[1]
            changes.append([name,i,use.sum(),(real&use).sum(),(use&real&pred).sum(),(use&~real&pred).sum(),a.sum(),(a&b).sum(),(~a&b).sum(),np.isfinite(gap).sum(),sep.sum(),np.nansum(sep&(r*gap>0)),np.isfinite(r*gap).sum(),np.nanmean(abs(r-gap)),np.nanmean(abs(gap)),np.nanmax(abs(gap)),np.mean(abs(X[i]-X[i+1])),np.max(abs(X[i]-X[i+1])),np.mean(abs(X[i:i+2]-F[i:i+2]))])
    for method,D,cost,rms,fields in preds():
        ps[method]=D
        t=label(D);r=roots(D);r[np.sign(D[...,0])!=E]=np.nan
        miss=valid&~np.isfinite(r);diff=abs(r-M)
        hit=S&(E!=0)&(t==E);fp=S&(t!=0)&(E==0)
        detail=[method,np.median(cost),cost.max(),(rms>.1).sum(),np.mean(abs(D-X)),(S&(t!=E)).sum(),hit.sum(),fp.sum(),miss.sum(),np.nanmean(diff),np.sum(diff<=1),np.sum(np.maximum(abs(r-L),abs(r-H))<=1)]
        result.append([*detail,*fieldscore(fields)])
        compare(method,D)
        for i in range(4):
            sub.append([method,i,cost[i],(rms[i]>.1).sum(),np.mean(abs(D[i]-X[i])),(S[i]&(t[i]!=E[i])).sum(),np.nanmean(diff[i]),np.sum(diff[i]<=1),np.sum(miss[i])])
    abstain(ps['prior1'],ps['prior2'],E,S)
    tab=pd.DataFrame(result,columns='method cpu maxcpu unstable d_mae errors tp fp missing root_mae hit1 cert1 n P nmax Pmax'.split());tab.to_csv('scores.csv',index=False);print(tab.round(4).to_string(index=False))
    tab=pd.DataFrame(changes,columns='method start stable changed tp fp sign10 tp10 fp10 both separate direction both_pred delta_mae mean_ref max_ref effect_diff max_diff grid'.split())
    tab.to_csv('changes.csv',index=False);print(tab[tab.method.isin(['old','prior1','constant'])].round(4).to_string(index=False))
    pd.DataFrame(sub,columns='method i cost unstable d_mae errors root_mae hit1 miss'.split()).to_csv('perworld.csv',index=False)
    rows=[]
    for i,j,s in np.ndindex(E.shape):
        row=dict(i=i,j=j,s=s,stable=S[i,j,s],label=E[i,j,s],lo=L[i,j,s],hi=H[i,j,s])
        for key,d in {'F':F,'X':X,**ps}.items():
            x=d[i,j,s]
            for a,u in zip([6,10,17],x):row[key+str(a)]=u
            row[key+'e']=label(x);row[key+'r']=root(x)
        rows.append(row)
    pd.DataFrame(rows).to_csv('audit.csv',index=False)
if __name__=='__main__':main()
