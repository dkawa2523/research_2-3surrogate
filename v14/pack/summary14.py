from score14 import *
def data():
    d=pd.read_csv('data/out.csv.gz').merge(pd.read_csv('data/keys.csv'),on='idx')
    return d.merge(pd.read_csv('data/forecast.csv'),on='idx')
def slice_arrays(g,cols=ecols):
    return {k:v.sort_values(['seed','b'])[cols].to_numpy().reshape(40,-1) for k,v in g.groupby('method')}
def intervals(a,b,rep=2000):
    rng=np.random.default_rng(402196)
    ix=np.c_[rng.integers(0,20,(rep,20)),rng.integers(20,40,(rep,20))]
    med=lambda a:np.concatenate([np.median(a[i],axis=(1,2)) for i in np.array_split(ix,40)])
    return np.percentile(100*(1-med(a)/med(b)),[2.5,97.5])
def main():
    d=data()
    rows=[];bounds=[]
    for (section,k),g in d.groupby(['section','mode'],sort=False):
        arr=slice_arrays(g)
        for t,a in arr.items():
            C=g[g.method==t][ccols].values
            rows.append([section,k,t,100*np.median(a),100*np.mean(a),100*np.quantile(a,.90),100*np.quantile(a,.99),100*np.median(C),100*g.estimated.median(),100*g.diff96.median(),100*g.samegrid.median(),100*g.diffnative.median()])
    z=pd.DataFrame(rows,columns='model input method error mean p90 p99 contrast estimated diff96 samegrid diffnative'.split())
    z.to_csv('data/summary.csv',index=False)
    print(z.pivot(index=['model','input'],columns='method',values='error').round(5).to_string(),flush=True)
    print(z.query('method=="old7"')[['model','input','estimated','samegrid','diff96']].round(6).to_string(index=False),flush=True)
    for (section,k),g in d.groupby(['section','mode'],sort=False):
        arr=slice_arrays(g)
        for t,h in [('v13','old7'),('v13','old1'),('v13seven','old7'),('v13B','old7B'),('native1','old7'),('native1','v13'),('native1','nodenative'),('native1','native7')]:
            a,b=arr[t],arr[h];gain=lambda a,b:100*(1-np.median(a)/np.median(b))
            lo,hi=intervals(a,b) if not np.array_equal(a,b) else (0.,0.)
            bounds.append([section,k,t,h,100*np.median(a),100*np.median(b),gain(a,b),lo,hi,np.mean(a<b),gain(a[:20],b[:20]),gain(a[20:],b[20:])])
    pd.DataFrame(bounds,columns='model input method baseline error base gain lo hi fraction aligned independent'.split()).to_csv('data/gain.csv',index=False)
if __name__=='__main__':main()
