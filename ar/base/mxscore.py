from mxfit import *
out=Path('../scores');out.mkdir(exist_ok=True)
nper=2*len(curr);nsingle=8*nper
indices={'single':np.arange(nsingle),'twin':np.arange(nsingle,len(tests))}
def findroots(j):
    h=[]
    for row in j.reshape(-1,len(curr),2):
        for y in row.T:
            u=np.flatnonzero(y[1:]*y[:-1]<0)
            h.append(curr[u]-y[u]*np.diff(curr)[u]/np.diff(y)[u])
    return h
def score(y,t):
    u,v=y.reshape(-1,2).T
    a,b=t.reshape(-1,2).T
    yp=u*v<0;tp=a*b<0
    ry=findroots(y);rt=findroots(t)
    err=[abs(j[0]-k[0])for j,k in zip(ry,rt)if len(j)==len(k)==1]
    return dict(TP=sum(yp&tp),FP=sum(yp&~tp),FN=sum(~yp&tp),TN=sum(~yp&~tp),signbad=sum(y*t<=0),Aerr=np.mean(abs(u+v-a-b))/2,Berr=np.mean(abs(u-v-a+b))/2,Jerr=np.mean(abs(y-t)),worst=np.max(abs(y-t)),total=sum(map(len,rt)),roots=sum(map(len,ry)),matched=len(err),missing=sum(max(len(k)-len(j),0)for j,k in zip(ry,rt)),extra=sum(max(len(j)-len(k),0)for j,k in zip(ry,rt)),rootMAE=np.mean(err) if err else np.nan,rootmax=max(err) if err else np.nan)
def rows(x,truth):
    r=np.arange(x.shape[-2],dtype=float)+.5
    weight=r[:,None]
    def norm(f):return np.sqrt(np.sum(f*f*weight,axis=(1,2,3)))
    def center(f):return f-f.mean(-1,keepdims=True)
    n,T,U=truth[:,0],truth[:,1],truth[:,3]
    eta=x[:,0];l=np.log(n);Ce=center(eta);Ct=center(l)
    nout=np.exp(eta)
    def dip(q):return spec(q)/q.mean(-1)
    return np.array([norm(nout-n)/norm(n),norm(np.exp(x[:,1]/2)-T)/norm(T),norm(np.exp(x[:,2])+np.exp(x[:,3])-U)/norm(U),norm(Ce-Ct)/norm(Ct),np.sqrt(np.sum(abs(dip(nout)-dip(n))**2*r,axis=(1,2))/np.sum(abs(dip(n))**2*r,axis=(1,2))),norm((eta-l).mean(-1,keepdims=True))*np.sqrt(eta.shape[-1])/norm(l),np.mean(abs(eta-l),axis=(1,2,3))]).T
fieldnames=['n','T','U','angular','local1','meanlog','logmae']
def reference(grid,ids):
    data=[];cost=0;res=[]
    for j in ids:
        with np.load(raw/f'{grid}{j:03}.npz')as f:
            assert np.allclose(f['pt'],tests[j])
            data.append(f['fields']);cost+=float(f['cpu']);res.append(max(f['stat'][1:6]))
    fields=np.stack(data)
    return fields,obs(fields[:,0],tests[ids])[0],cost,max(res)
def direct_proj(key,q):
    n,l=int(q['n']),int(q['l'])
    R=q['R'];w=q['w'];dims=tuple(q['dims']);method=str(q['method'])
    b=axis(train,n,l,w,dims)
    Q=np.linalg.solve(R.T,features(train,method).T).T
    yt=np.linalg.solve(R.T,features(tests,method).T).T
    return (axis(tests,n,l,w,dims)-yt@(Q.T@b)).reshape(len(tests),*dims)
def compactfile(key):
    return out/f'compact_{key}.npz'
def extract(key,truth):
    path=models/key;cache=compactfile(key)
    if cache.exists():return
    f=np.load(path/'fit.npz')
    logs=f['log'];pred=f['point']
    sel=set([8,12,16])
    for cap in [60,100]:
        u=np.flatnonzero(logs[:,5]<=cap)
        if len(u):sel.add(max(u)+1)
    metrics=[];idx=[];swapped=[]
    for it in sorted(sel):
        x=saved(key,it,tests)
        j=obs(np.exp(x[:,0]),tests)[0]
        assert np.allclose(j,pred[it-1],rtol=1e-10,atol=1e-13)
        idx.append(it);metrics.append(rows(x,truth))
    if '_init_' in key:
        r=direct_proj(key,f)
        for it in (8,12,16):
            x=saved(key,it,tests);x[:,0]+=r[:,0]
            swapped.append(obs(np.exp(x[:,0]),tests)[0])
    np.savez_compressed(cache,log=logs,point=pred,sel=np.array(idx),field=metrics,swap=swapped)
def analyze(detail=True):
    T,j,c,r=reference('M',range(len(tests)))
    print('M',len(j),c,r)
    frame=pd.DataFrame(tests,columns=['I','H','D','S','phi']);frame['M']=j
    records=[];curves=[];root=[];swaps=[];fld=[];pairs=[]
    def report(n,g,ep,cpu,calls,y,field=None):
        framecols[n+'_'+g]=y
        for part,ids in indices.items():
            a=score(y[ids],j[ids])
            if field is not None:a.update(dict(zip(fieldnames,field[ids].mean(0))))
            records.append(dict(model=n,limit=g,split=part,ep=ep,cpu=cpu,calls=calls,**a))
        for k,ri in enumerate(findroots(y)):root.append((n,g,k//2,90*(k%2),len(ri),ri[0]if len(ri)==1 else np.nan))
    framecols={}
    report('M','truth',0,0,0,j)
    hf=sorted(int(a.stem[1:])for a in raw.glob('H*.npz'))
    if len(hf)==64:
        th,jh,ch,rh=reference('H',hf)
        print('H',len(hf),ch,rh)
        frame.loc[hf,'Hgrid']=jh
        a=[dict(split=p,**score(j[np.array(hf)[sl]],jh[sl]))for p,sl in [('single',slice(32)),('twin',slice(32,None)),('all',slice(None))]]
        pd.DataFrame(a).to_csv(out/'mesh.csv',index=False)
    for path in sorted(models.glob('*/fit.npz')):
        key=path.parent.name
        if detail:extract(key,T)
    for path in sorted(out.glob('compact_*.npz')):
        name=path.stem[8:];f=np.load(path);pred=f['point'];logs=f['log']
        for row,y in zip(logs,pred):
            curves.append(dict(model=name,ep=int(row[0]),cpu=row[5],calls=row[1],axcost=row[2],rproj=row[6],rfull=row[7],train_gap=row[8],test_gap=row[9],**score(y[:nsingle],j[:nsingle])))
        for g in ('60s','100s','8it','12it','16it'):
            if g.endswith('s'):
                u=np.flatnonzero(logs[:,5]<=int(g[:-1]))
                if not len(u):continue
                ii=max(u)
            else:ii=int(g[:-2])-1
            if ii+1 not in f['sel']:continue
            fields=f['field'][list(f['sel']).index(ii+1)]
            report(name,g,ii+1,logs[ii,5],logs[ii,1],pred[ii],fields)
            if g in ('8it','12it','16it'):
                for k,b in enumerate(fields):fld.append((name,g,k,*b))
        if '_init_' in name:
            keep=compactfile(name.replace('_init_','_keep_'))
            if keep.exists():
                v=np.load(keep)['point']
                for it,yy in zip((8,12,16),f['swap']):
                    a=pred[it-1][:nsingle];b=v[it-1][:nsingle];c1=yy[:nsingle]
                    swaps.append((name,it,np.mean(abs(a-b)),np.mean(abs(a-c1)),np.mean(abs(c1-b)),np.mean(abs(j[:nsingle]-a)),np.mean(abs(j[:nsingle]-c1)),np.mean(abs(j[:nsingle]-b))))
    classic=Path('../../mxclassic/data')
    if (classic/'budget.csv').exists():
        y=pd.read_csv(classic/'prediction.csv')
        assert np.allclose(y.iloc[:,:5],tests)
        for q in pd.read_csv(classic/'budget.csv').itertuples():
            report('T'+str(q.code),'build',0,q.cpu,q.calls,y['T'+str(q.code)].values)
    df=pd.concat([frame,pd.DataFrame(framecols)],axis=1)
    df.to_csv(out/'outputs.csv',index=False)
    pd.DataFrame(records).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(curves).to_csv(out/'history.csv',index=False)
    pd.DataFrame(root,columns='model limit geometry phase count I'.split()).to_csv(out/'roots.csv',index=False)
    pd.DataFrame(fld,columns=['model','limit','test']+fieldnames).to_csv(out/'fields.csv',index=False)
    pd.DataFrame(swaps,columns='model ep total direct propagated initMAE swapMAE keepMAE'.split()).to_csv(out/'swaps.csv',index=False)
if __name__=='__main__':analyze(len(sys.argv)==1)
