from freeze import *
from angle import predict as approx
Sdir=Path('../scores')
def meanabs(v):
    v=np.array(v);return np.nanmean(abs(v))if np.isfinite(v).any()else np.nan
def maximum(v):
    v=np.array(v);return np.nanmax(abs(v))if np.isfinite(v).any()else np.nan
def refs(ps):
    rows=[];truth={}
    for phi in ps:
        for c in range(20):
            v=np.load(raw/f'r{phi}_{c}.npz');z=v['diag'];q=v['J']
            assert np.allclose(v['points'][:9],testpts[9*c:9*c+9])
            rows.append([phi,c,c//2,c%2,int(v['count']),v['root'].item(),v['refined'].item(),v['cpu'].sum(),len(z),np.max(z[:,1:6]),np.max(z[:,7]),q[-1].imag if len(q)>9 else np.nan])
            truth[phi,c]=q[:9]
    r=pd.DataFrame(rows,columns='phi curve case split trueN rough truth cpu solves res energy transverse'.split())
    r.to_csv(Sdir/'reference.csv',index=False)
    return r,truth
def calc(ps):
    fc=pd.read_csv(Bdir/'forecast.csv')
    r,truth=refs(ps)
    rows=[];costs=[]
    for phi,k in product(ps,methods):
        f=np.load(Bdir/f'{k}{phi}.npz')
        u=json.loads((Bdir/f'probe{phi}.json').read_text())['3']
        sec=json.loads((Bdir/f'sec{phi}.json').read_text())
        for it in (10,16):
            a=fc[(fc.phi==phi)&(fc.method==k)&(fc['iter']==it)].merge(r,on=['phi','curve']).sort_values('curve')
            log=f['logs'][it-1]
            ex=float(a.extra.iloc[0]);cp=u['cpu'] if k=='free' else 0.
            costs.append([phi,k,it,int(f['rank']),int(log[1])+(60 if k=='free'else 0),*log[2:6],ex,cp,sum(log[2:6])+ex+cp,log[-2],log[-1],u['scores'].get(k,np.nan),sec['scores'].get(k,np.nan),sec['cpu']])
            pred=f['pred'][it-1].reshape(10,2,9)
            for c in range(10):
                q=a.iloc[c*2:c*2+2];j0,j1=[truth[phi,c*2+h]for h in (0,1)]
                dd=j1.real-j0.real;dh=pred[c,1].real-pred[c,0].real
                miss=np.maximum(q.trueN-q['count'],0).sum();false=np.maximum(q['count']-q.trueN,0).sum()
                u0,u1=q.truth.to_numpy();v0,v1=q.refined.to_numpy()
                shift=1000*(u1-u0);p=1000*(v1-v0)
                erroot=(q.refined-q.truth).values*1000
                er0=1000*(q.root-q.rough).values
                rows.append([phi,k,it,c,int(miss),int(false),u0,u1,v0,v1,*erroot,shift,p,p-shift,*er0,er0[1]-er0[0],1e6*meanabs(dh-dd),1e6*meanabs(dd),1e6*np.sqrt(np.mean((dh-dd)**2)),1e6*meanabs(pred[c].real-np.array([j0,j1]).real)])
    f=pd.DataFrame(rows,columns='phi method it case miss false I0 I1 hat0 hat1 err0 err1 shift hatshift errshift rough0 rough1 roughshift dj scalej rmsej j'.split())
    f['absE']=abs(f.errshift)
    costs=pd.DataFrame(costs,columns='phi method it rank calls single c2 diff query extra pilot total projected raw press sec seccpu'.split())
    costs.to_csv(Sdir/'costs.csv',index=False);f.to_csv(Sdir/'cases.csv',index=False)
    scores=[]
    for p in list(ps)+[-1]:
        for k,it in product(methods,(10,16)):
            q=f[(f.method==k)&(f.it==it)];c=costs[(costs.method==k)&(costs.it==it)]
            if p!=-1:q=q[q.phi==p];c=c[c.phi==p]
            e=q[['err0','err1']].values;de=q.errshift
            ae=meanabs(e);ad=meanabs(de)
            ok=q.miss.sum()+q.false.sum()==0
            scores.append([p,k,it,int(c['rank'].iloc[0]),c.calls.iloc[0],c.total.mean(),q.miss.sum(),q.false.sum(),np.isfinite(e).sum(),de.count(),ae,ad,maximum(e),maximum(de),q.dj.mean(),q.j.mean(),meanabs(q.roughshift),meanabs(q[['rough0','rough1']]),int(ok and ae<=100 and ad<=4),int(ok and ae<=150 and ad<=6)])
    s=pd.DataFrame(scores,columns='phi method it rank calls cpu miss false nroots npairs abs shift worst0 worstshift dj j coarseD coarseI strict std'.split())
    s.to_csv(Sdir/'scores.csv',index=False)
    print(s[(s.phi==-1)].round(4).to_string(index=False))
    for p in ps:print(p,s[(s.phi==p)&(s.it==10)][['method','miss','false','abs','shift','dj']].round(4).to_string(index=False))
    if len(ps)==3:
        phasecheck(truth)
        if len(list(raw.glob('g*_*.npz'))):grid(f)
def phasecheck(truth):
    rows=[]
    for k in ('truth',*methods):
        for it in ([0] if k=='truth' else [10,16]):
            gr=lambda phi:np.array([truth[phi,c]for c in range(20)])
            y=gr(45)
            z=approx(gr(0),gr(90)) if k=='truth' else np.load(Bdir/'interpolate.npz')[k][it-1].reshape(20,9)
            y1=y if k=='truth' else np.load(Bdir/f'{k}45.npz')['pred'][it-1].reshape(20,9)
            est=np.array([roots(Iset,j.real)for j in z]);tr=np.array([roots(Iset,j.real)for j in y])
            d=(est[:,1]-tr[:,1])*1000
            rows.append([k,it,meanabs(z.real-y.real),maximum(z.real-y.real),meanabs(y1.real-y.real),meanabs(z.imag-y.imag),maximum(z.imag-y.imag),meanabs(y1.imag-y.imag),abs(est[:,0]-tr[:,0]).sum(),meanabs(d),meanabs(d[1::2]-d[::2]),meanabs(y.real),meanabs(y.imag)])
    p=pd.DataFrame(rows,columns='method it re maxre ownre im maxim ownim mismatch I D scaleR scaleI'.split())
    p.to_csv(Sdir/'phase.csv',index=False);print(p[p.it!=16].to_string(index=False))
def grid(f):
    rows=[]
    for i in sorted(raw.glob('g*_*.npz')):
        phi,j=map(int,i.stem[1:].split('_'))
        if j%2:continue
        path=raw/f'g{phi}_{j+1}.npz'
        if not path.exists():continue
        a=np.load(i);b=np.load(path)
        d=f[(f.phi==phi)&(f.case==j//2)&(f.it==10)]
        for k in methods:
            o=d[d.method==k].iloc[0];dk=(b['x']-a['x'])*1e3
            rows.append([phi,j//2,k,a['x'].item(),b['x'].item(),(a['x']-a['u'])*1e3,(b['x']-b['u'])*1e3,dk,dk-o['shift'],o.hatshift-dk,o.errshift])
    if rows:
        g=pd.DataFrame(rows,columns='phi case method H0 H1 diff0 diff1 Hshift HD errH errM'.split());g.to_csv(Sdir/'grid.csv',index=False)
        print(g.groupby('method')[['diff0','diff1','HD','errH','errM']].agg(meanabs))
if __name__=='__main__':calc(phases[:int(sys.argv[1])] if len(sys.argv)>1 else phases)
