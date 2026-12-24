from phase import *
def refine(x,j,a,b):
    if not np.isfinite(a):return np.nan
    i=min(len(x)-1,np.searchsorted(x,a));i-=int(b*j[i]>0)
    return a-b*(x[i]-a)/(j[i]-b) if b!=0. else a
def full(ds,k,p):
    folder=here.parent
    q=np.loadtxt(folder/'data'/(ds+'.csv'),skiprows=1,delimiter=',')
    x=q[:9,0]
    def ref(p):
        vals=[np.load(folder/f'raw/{"v" if ds=="A" else "r"}{p}_{i}.npz') for i in range(len(q)//9)]
        return np.array([t['J'][:9] for t in vals]),np.array([float(t['refined'])for t in vals])
    y,r=ref(p)
    def func(q):
        if k.startswith('direct'):return predict(q,p,plan=k[-2:],aux='self',limit='coeff')
        if k=='same':return proj(q,45)
        return proj(q,p,k)
    z=func(q).reshape(-1,9)
    assert all(np.sum(np.signbit(j[:-1])!=np.signbit(j[1:]))<=1 for j in z.real)
    a=np.array([root(j)for j in z])
    b=q[::9].copy();b[:,0]=np.nan_to_num(a,nan=11.5)
    extra=func(b)
    t=np.array([refine(x,j.real,i,c.real)for j,i,c in zip(z,a,extra)])
    e=(t-r)*1e3;diff=transform(ref(45)[0],p)-y
    for i in range(len(t)):
        yield (ds,k,p,i,r[i],t[i],int(np.isfinite(r[i])and not np.isfinite(t[i])),int(np.isfinite(t[i])and not np.isfinite(r[i])),e[i],e[i]-e[i-1] if i%2 else np.nan,1e6*np.mean(abs((z-y)[i].real)),1e6*np.mean(abs(diff[i].real)),1e6*np.max(abs(diff[i].real)))
def analyze():
    a=pd.DataFrame([x for ds in 'AB' for k in ['same','directK4','directK6','K4','path','K6']for p in [0,45,90]for x in full(ds,k,p)],columns='ds k phi i ref pred miss fp e shift j transfer maximum'.split())
    a.to_csv(here/'individual.csv',index=False)
    t=a[a.k.isin(['directK4','directK6','K4','path','K6'])].groupby(['ds','phi','i']).e.count()
    m=a[[t.loc[i]==5 for i in zip(a.ds,a.phi,a.i)]].copy()
    for b in [a,m]:
        print(b.groupby(['ds','k']).agg({'miss':'sum','fp':'sum','e':lambda x:x.abs().mean(),'shift':lambda x:x.abs().mean(),'j':'mean','transfer':'mean','maximum':'max'}).to_string())
    print('non45');print(a.query("phi!=45").groupby(['ds','k']).agg({'miss':'sum','fp':'sum','e':lambda x:x.abs().mean(),'shift':lambda x:x.abs().mean(),'j':'mean','transfer':'mean','maximum':'max'}).to_string())
    print('worst deviation from direct training', (a.query("k=='K4'").e.to_numpy()-a.query("k=='directK4'").e.to_numpy())[np.isfinite(a.query("k=='K4'").e)].__abs__().max())
def fresh():
    out=pd.read_csv(here/'fresh.csv',float_precision='round_trip');t=pd.read_csv(here/'locked.csv',float_precision='round_trip');assert np.allclose(out.values[:,:7],t.values[:,:7])
    res=[]
    for (p,s),g in out.groupby(['phi','S']):
        z=t.iloc[g.index]
        y=proj(z.values[:,:6],p)
        assert np.max(abs(y.real-z.J.to_numpy()))<1e-14
        a=root(g.J.to_numpy());b=root(y)
        res.append([p,s,a,b,1e3*(b-a),np.mean(abs(y.real-g.J))*1e6,np.max(g.residual)])
    df=pd.DataFrame(res,columns='phase S reference predicted error J_mae res'.split())
    print(df);print('twin minus single in mA');print(df.diff().iloc[1::2,2:4]*1e3)
    df.to_csv(here/'roots.csv',index=False)
def tuned():
    x=pd.read_csv(here/'test.csv')
    y=x.pivot(index='eps',columns='phase',values='J');y['trans']=x.query('phase==45').set_index('eps').imag;y['odd']=(y[90]-y[0])/2;y['even']=(y[90]+y[0])/2;y['diff']=y['trans']-y.odd
    print(y*1e6);print(np.polyfit(np.log(y.index.to_numpy()),np.log(abs(y)),1)[0])
if __name__=='__main__':
    tuned();analyze()
    if (here/'fresh.csv').exists():fresh()
def audit():
    x=pd.read_csv(here/'audit.csv',float_precision='round_trip')
    t=pd.read_csv(here/'fresh.csv',float_precision='round_trip')
    rows=[]
    for (p,s),g in t.groupby(['phi','S']):
        z=x[x.S==s]
        assert np.allclose(z.values[:,:6],g.values[:,:6])
        yy=transform(z.J.to_numpy()+1j*z.imag.to_numpy(),p)
        diff=1e6*(yy.real-g.J.to_numpy())
        rows.append([p,s,root(g.J.to_numpy()),root(yy),1e3*(root(yy)-root(g.J.to_numpy())),abs(diff).mean(),abs(diff).max(),1e6*np.mean(abs(yy.imag-g.imag.to_numpy()))])
    d=pd.DataFrame(rows,columns='phase S ref pred error mean maximum perp'.split())
    print('45 deg full to 21,63');print(d.to_string(index=False))
    d.to_csv(here/'transfer.csv',index=False)
if __name__=='__main__' and (here/'audit.csv').exists():audit()
