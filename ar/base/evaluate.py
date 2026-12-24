from operator_test import *
def step_weight(archive, path, step):
    # Fresh training writes a single NPZ. Distributed checkpoints keep intermediate steps separately.
    key = f'w{step}'
    if key in archive:
        return archive[key]
    return np.load(path.parent / 'steps' / f'{path.stem}_{key}.npy')

def anskey(mode,p,folder,kind,step=14):
    path=Path('../'+folder)
    source=path/f'{mode}{p}.npz'
    a=np.load(source)
    w=step_weight(a,source,step);tim=a['logs'][step-1,2]
    c=None;cost=0
    if mode=='warm' or kind=='state':
        ax=np.load(d/'old.npz')
        c=ax['co'];cost=float(ax['cpu']+ax['choose'])
    if kind=='single':v=np.zeros((4,w.shape[1]))
    else:
        g=np.load(path/f'delta{mode}{p}.npz')
        v=g[kind];tim+=g['log'+kind][-1,2]
    return w,v,c,tim,cost
def pred(q,p,kind,params):
    w,v,c=params[:3]
    u=umat(q)
    n=13*12*18
    x=u@w[:,:n]
    if kind!='single':x+=vmat(q,w,kind,c)@v[:,:n]
    return J((x.reshape(-1,13)@T.T).reshape(len(q),-1),p)
def outcomes(q,p,kind,params):
    z=pred(q,p,kind,params).reshape(-1,9)
    n,x=np.array([roots(Iset,v.real)for v in z]).T
    b=q[::9].copy();b[:,0]=np.nan_to_num(x,nan=11.5)
    extra=pred(b,p,kind,params)
    r=[refine(Iset,h.real,u,e.real)for h,u,e in zip(z,x,extra)]
    return z,n,np.array(r)
def read(ds,q,p):
    lines=[]
    for j,pts in enumerate(q.reshape(-1,9,6)):
        v=np.load(raw/f'{"v" if ds=="A" else "r"}{p}_{j}.npz')
        assert np.allclose(v['points'][:9],pts)
        lines.append((v['J'][:9].real,int(v['count']),float(v['refined'])))
    return tuple(np.array(a)for a in zip(*lines))
def ma(z):
    v=np.asarray(z)
    return np.nanmean(abs(v)) if np.isfinite(v).any() else np.nan
def evaluate(folders):
    detail=[];single_err=[];timecost=[];shift=[];signed=[]
    for p in phases:
        old=np.load(f'../inputs/wold{p}.npz')
        w,v=anskey('warm',p,'task','state')[:2]
        print('check warm',p,np.max(abs(w-old['w'])),np.max(abs(v-old['v'])))
        assert np.allclose(w,old['w'],atol=1e-9) and np.allclose(v,old['v'],atol=1e-9)
        for ds,q in [('A',fresh),('B',prevq)]:
            ref,n0,r0=read(ds,q,p)
            assert n0.max()<=1
            for folder,mode in product(folders,['warm','cold']):
                a=np.load(f'../{folder}/{mode}{p}.npz')
                for step in [4,7,10,14,18]:
                    b=q.reshape(-1,2,9,6)[:,0].reshape(-1,6)
                    params=anskey(mode,p,folder,'single',step)
                    j,n,r=outcomes(b,p,'single',params)
                    for i,x in enumerate(j):
                        single_err.append([ds,folder,mode,p,step,i,ma(x.real-ref[2*i])*1.e6,int(max(0,n0[2*i]-n[i])),int(max(0,n[i]-n0[2*i])),(r[i]-r0[2*i])*1.e3,*a['logs'][step-1,2:]])
                for kind in ['current','self','state']:
                    params=anskey(mode,p,folder,kind)
                    tic=clock();z,n,r=outcomes(q,p,kind,params);infer=clock()-tic
                    timecost.append([ds,folder,mode,kind,p,*params[-2:],infer])
                    for k in range(len(n)//2):
                        j=2*k;ix=slice(j,j+2)
                        err=(r[ix]-r0[ix])*1.e3
                        count=n[ix]-n0[ix]
                        detail.append([ds,folder,mode,kind,p,k,*n0[ix],*n[ix],int(np.maximum(0,-count).sum()),int(np.maximum(0,count).sum()),*r0[ix],*r[ix],*err,err[1]-err[0],ma(z[ix].real-ref[ix])*1e6,ma(np.diff(z[ix].real-ref[ix],axis=0))*1.e6])
                    if kind in ('self','state'):
                        for pt,eta,eta0 in zip(q[::18],implicit(q[::18],params[0]),model(q[::18],np.load(d/'old.npz')['co'])[-1]):
                            if kind=='self':signed.append([ds,folder,mode,p,*pt,eta,eta0])
    out=Path('../scores')
    fd=pd.DataFrame(detail,columns='ds folder init aux phi case n0 n1 est0 est1 miss false r0 r1 q0 q1 e0 e1 shift J dJ'.split())
    cols=['ds','folder','init','aux']
    a=pd.DataFrame(timecost,columns=cols+['phi','training','axis','infer'])
    f=pd.DataFrame(single_err,columns='ds folder init phi step case J miss false err cpu projected raw'.split())
    sn=f.groupby('ds folder init step'.split()).agg(dict(J='mean',miss='sum',false='sum',err=ma,cpu='mean',projected='mean',raw='mean')).reset_index()
    pd.DataFrame(signed,columns='ds folder init phi I H P a D S self teacher'.split()).to_csv(out/'internal.csv',index=False)
    scores=[]
    for key,g in fd.groupby(cols):
        c=a[(a[cols]==key).all(axis=1)];x=g[['e0','e1']].to_numpy()
        scores.append([*key,g.miss.sum(),g.false.sum(),np.isfinite(x).sum(),g['shift'].count(),ma(x),ma(g['shift']),g.J.mean(),g.dJ.mean(),c.training.sum()+c.axis.iloc[0]+c.infer.sum(),np.nanmax(abs(x)) if np.isfinite(x).any() else np.nan])
    h=pd.DataFrame(scores,columns=cols+'miss false n pairs I shift J dJ seconds worstI'.split())
    for file,t in [('cases',fd),('scores',h),('cost',a),('trajectory',sn),('singlecases',f)]:
        t.to_csv(out/(file+'.csv'),index=False)
    print(h.round(4).to_string(index=False));print(sn[sn.ds=='A'].round(6).to_string(index=False))
    for k,g in fd.groupby('ds folder init'.split()):
        print(k,'root minmax',g[['est0','est1']].to_numpy().min(),g[['est0','est1']].to_numpy().max())
if __name__=='__main__':evaluate(['task','guard'] if len(sys.argv)==1 else ['task'])
