"""Post-X partial exploratory. Transfer at a single fixed current. No fit."""
from aux46 import *
def one(v,a,b,ix=2):
    u,l,r=extract(v)
    df=contrast(b['V'])[...,ix]-contrast(a['V'])[...,ix]
    y=u+df[...,None]
    out=np.array([[rootone(curr[J],v,ll) for v in line] for ll,line in zip(l,y)])
    return out,label(y)
def score(g='X'):
    t=pd.read_csv('results/labels'+g+'.csv')
    z=t.query('strong')
    a=np.load('forecast/proxy0F12.npz');b=np.load('forecast/proxy0'+('Ynew' if g=='Y' else g)+'12.npz')
    for ix in J:
        rows=[]
        for k in t.k.unique():
            r,L=one(np.load(f'forecast/near{k}F12.npz'),a,b,ix)
            d=t[t.k==k].copy()
            d['r']=r[d.j,d.s];d['l']=L[d.j,d.s]
            rows.append(d)
        v=pd.concat(rows)
        z=v[v.strong];e=(z.r-z.fine).abs()
        print(g,ix,'bad',sum((v.l!=v[g+'lab'])&v.stable),'avg',e.mean()*1e3,'med',e.median()*1e3,'max',e.max()*1e3,'n',e.count(),'grid shift',abs(z.r-z.f-z.refshift).mean()*1e3)
        if ix==2:v.to_csv(f'results/narrow{g}.csv',index=False)
if __name__=='__main__':
    for g in sys.argv[1]:score(g)
