"""Two new devices. No elevated-fidelity coupled 3D data enter the forecasts."""
from budget50 import *
from budget_score50 import normed
import budget50 as budget
from analysis50 import roots
fresh=[((30,48,66),34,31,40,83,12,(136,20)),((22,37,52,67),18,34,42,76,14,(12,140))]
devices.extend([make(*v) for v in fresh])
fresh_js=[5,6]
assert devices==refb.geo and len(devices)==7
def runone(job):
    repeat,k,med,order=job
    tic=process_time()
    setup(k)
    G['C47']=design.grids['C47']=(18,15,24,7,order)
    kind='post' if order==6 and k==med else 'base'
    path=Path('blind')/str(order)
    path.mkdir(parents=True,exist_ok=True)
    filename=f'b{k}_{kind}10.npz'
    with tempfile.TemporaryDirectory() as p:
        dst=str(path) if repeat==0 else p
        with redirect_stdout(io.StringIO()):budget.trial(k,10,kind,dst,[devices[j] for j in fresh_js])
        sec=process_time()-tic
        out=np.load(Path(dst)/filename)
        if repeat:
            prior=np.load(path/filename)
            for a in ['low','D','L']+(['post14'] if kind=='post' else []):
                np.testing.assert_allclose(out[a],prior[a],atol=1.e-9,rtol=1.e-10)
        return [repeat,k,med,order,sec+out['ca'].item()]
def load(k,m,rep):
    kind='post' if m==6 and k==rep else 'base'
    return dict(np.load(f'blind/{m}/b{k}_{kind}10.npz'))
def process(t):
    rep=int(t.med.iloc[0]);a=load(rep,6,rep)
    clock=[];rows=[];vox=[]
    for mode in ['6','10','share']:
        sec=0
        for k in ks[1:]:
            b=load(k,10 if mode=='10' else 6,rep)
            for u,j in enumerate(fresh_js):
                start=process_time()
                L,D=b['L'][u],b['D'][u]
                v=b['low'][u].copy()
                if mode=='share':
                    v+=v.mean(0)[...,8,None]*(normed(a['post14'][u])-normed(a['low'][u]))
                if not (v.min()>0):raise ArithmeticError((k,j,mode,'negative'))
                r=roots(ct(v),v)
                if L.max()<7:
                    _,z=estimate_band(np.concatenate([v[:,:1],v],axis=1),L,D,'fold')
                    label=z[:,3];lv=z[:,1]
                else:label=lv=np.full(8,np.nan)
                sec+=process_time()-start
                for s in range(8):rows.append([k,j,s,mode,r[s],label[s],lv[s],ct(v)[-1,s],L.max()])
                for i,p in np.ndindex(4,2):vox.append([k,j,p,amp[i],mode,*v[p,i]])
        clock.append([mode,sec])
    pd.DataFrame(clock,columns=['rule','extra']).to_csv('blind/output.csv',index=False)
    pd.DataFrame(rows,columns='k j s rule pred label d7 d17 lower'.split()).to_csv('blind/forecast.csv',index=False)
    pd.DataFrame(vox,columns='k j p I rule'.split()+[f'd{i}' for i in range(9)]).to_csv('blind/values.csv',index=False)
def run(reps):
    rows=[] if 0 in reps else pd.read_csv('blind/times.csv').values.tolist()
    for r in reps:
        rep,t=central()
        jobs=list(product([r],ks[1:],[rep],[6,10]));np.random.default_rng(5000+r).shuffle(jobs)
        with Pool(4,maxtasksperchild=1) as pl:
            for row in pl.imap_unordered(runone,jobs):
                rows.append([*row,t]);print(row,flush=True)
        f=pd.DataFrame(rows,columns='rep k med order cpu diag'.split());f.to_csv('blind/times.csv',index=False)
        if r==0:process(f)
if __name__=='__main__':run([int(x) for x in sys.argv[1:]])
