"""Does K=2 recover the correct physics? Same saved predictions versus polar profiles."""
import numpy as np,pandas as pd
from use import predict
def modes(x):
    a=np.fft.ifft(x,axis=-1)[:,1:5]
    return a/x.mean(-1,keepdims=True)*np.exp(1j*np.pi*np.arange(1,5)/32)
def main():
    records=[]
    for ds in ['A','B']:
        pts=np.loadtxt('data/'+ds+'.csv',delimiter=',',skiprows=1)
        for p in [0,45,90]:
            prof=np.vstack([np.load('raw/'+('v' if ds=='A' else 'r')+f'{p}_{j}.npz')['prof'][:9]for j in range(len(pts)//9)])
            assert prof.shape==(len(pts),32)
            ref=modes(prof)
            for key in ('K6','path','K4','K2'):
                pp=[]
                for q in np.array_split(pts,6):
                    t=predict(q,p,key,'self',limit='coeff',fields=True)
                    f=np.einsum('bij,i->bj',t['ne_m3'][:,:4,:9].mean(axis=1),np.arange(1,18,2))
                    a=modes(f);pp.append(a)
                    assert abs(a[:,0]*np.exp(-1j*np.deg2rad(p))-t['C']).max()<1.e-12
                z=np.vstack(pp)
                for n in range(4):
                    tru=ref[:,n];est=z[:,n]
                    records.append([ds,p,key,n+1,len(tru),np.vdot(tru,tru).real,np.vdot(est,est).real,np.vdot(est-tru,est-tru).real])
    t=pd.DataFrame(records,columns='ds phase plan m n true predicted diff'.split())
    t.to_csv('scores/spatial_raw.csv',index=False)
    h=t.groupby(['ds','plan','m']).sum(numeric_only=True).reset_index()
    h['error']=np.sqrt(h['diff']/h.true);h['amplitude']=np.sqrt(h.predicted/h.true)
    print(h[['ds','plan','m','error','amplitude']].round(5).to_string(index=False))
    h.to_csv('scores/spatial.csv',index=False)
    y=pd.read_csv('scores/trunc_cases.csv')
    t=y[y.aux=='self']
    for ds in ['A','B']:
        s=t[t.ds==ds]
        errs={}
        for key in ('K6','K2','path','K4'):
            f=s[s.plan==key].sort_values(['phi','case'])
            errs[key]=f[['e0','e1']].values.ravel()
        ok=np.isfinite(np.sum(list(errs.values()),axis=0))
        v=errs['K6'][ok];w=errs['K2'][ok]-v
        print(ds,len(v),'maes',*[np.mean(abs(errs[k][ok]))for k in ('K6','path','K4','K2')], 'squared',np.mean(v**2),np.mean(w**2),2*np.mean(v*w),np.mean((v+w)**2),'alignment',np.dot(v,w)/np.linalg.norm(v)/np.linalg.norm(w))
if __name__=='__main__':main()
