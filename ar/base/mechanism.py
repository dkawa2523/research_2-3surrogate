"""Exact finite difference split for normalized density moments. Diagnostics only."""
from exam import *
def crop(a):
    return a[:,:N//4].reshape(len(a),12,18,32)[:,:4,:9].reshape(len(a),-1)
def pack(key,p,q):
    f=coeffs('state',key,p)
    u,v,b,_=model(q,f['co'])
    a=np.c_[u,v]
    w=crop(np.vstack([f['wu'],f['v']]))
    h=np.repeat(b[:,0,:4,:9].reshape(len(q),-1),32,axis=1)
    x=a@w+h
    n=np.exp(x)*np.tile(np.repeat(np.arange(1,18,2),32),4)
    n/=n.sum(axis=1,keepdims=True)
    return n,h,a,w
def dot(n,x):return (n*x).sum(1)
def diagnosis(ds,q):
    rows=[]
    for p in phases:
        n,h,a,w=pack('old',p,q)
        v=np.tile(np.cos((np.arange(32)+.5)*np.pi/16-np.deg2rad(p)),36)
        for k in ['rotate','D','D9','tiltD','flip','half','star']:
            m,b,u,g=pack(k,p,q)
            y=np.log(m)-np.log(n)
            L=np.divide(m-n,y,out=n.copy(),where=abs(y)>1.e-9)
            K=L*(v-(L@v/L.sum(1))[:,None])
            assert np.max(abs(K.sum(1)))<1.e-13
            z=np.c_[dot(K,b-h),dot(K,(u-a)@((w+g)/2)),dot(K,((u+a)/2)@(g-w)),(m-n)@v]
            assert np.max(abs(z[:,:3].sum(1)-z[:,-1]))<1.e-13
            for key,value in [(k,m@v),('old',n@v)]:
                assert np.max(abs(np.load(Bdir/f'{ds}_state_{key}_{p}.npz')['J'].real.ravel()-value))<1.e-12
            for j,x in enumerate(z):rows.append([ds,k,p,j//18,(j//9)%2,q[j,0],*(1e6*x)])
    return rows
def analyze2():
    a=pd.DataFrame(diagnosis('new',fresh)+diagnosis('old',prevq),columns='ds design phi case split I B eta refit net'.split())
    a.to_csv('../scores/moment.csv',index=False)
    aa=a.groupby(['ds','design'])[['B','eta','refit','net']].agg(lambda x:abs(x).mean())
    aa['ratio']=aa.net/aa[['B','eta','refit']].sum(axis=1)
    aa.to_csv('../scores/moment_mean.csv')
    print(aa.round(3))
    t=pd.read_csv('../scores/cases.csv')
    r=pd.read_csv('../scores/reference.csv')
    for name in ['new','old']:
        f=t[t.ds==name];z=r[r.ds==name]
        print('counts',name,z['count'].value_counts())
        print('true shift',f[f.method=='state_old']['shift'].describe())
    costs=pd.read_csv('../scores/cost.csv');z=costs[costs.ds=='new']
    x=z.groupby('method').agg(dict(design='first',axis='first',training='sum',infer='sum'))
    x['total']=x.sum(axis=1);x.to_csv('../scores/cpu.csv');print(x.round(4))
    out=[]
    for ds in ['new','old']:
        for method,g in t[t.ds==ds].groupby('method'):
            for _,v in g.iterrows():
                p=int(v.phi)
                for b in [0,1]:
                    j=int(v['case'])*2+b
                    ref=raw/f'v{p}_{j}.npz' if ds=='new' else Path(f'../archive/r{p}_{j}.npz')
                    y=np.load(ref)['J'].real[:9]
                    h=np.load(Bdir/f'{ds}_{method}_{p}.npz')['J'][j].real
                    # A sufficient sampled-sign condition, not a continuous-root certificate
                    n0=int(v[f'n{b}']);n1=int(v[f'phat{b}'])
                    out.append([ds,method,p,v['case'],b,n0,n1,np.signbit(y[0])!=np.signbit(h[0]),np.signbit(y[-1])!=np.signbit(h[-1]),y[0],h[0],y[-1],h[-1],np.min(abs(y)),np.max(abs(y-h))])
    e=pd.DataFrame(out,columns='ds method phi case split true predicted low_flip high_flip low low_hat high high_hat margin sup_error'.split())
    e.to_csv('../scores/endpoints.csv',index=False)
    assert len(e)==14*108
if __name__=='__main__':analyze2()
