"""Post-hoc deletion diagnostics on follow-up. No predictions tuned by this."""
from fresh import *
def analysis():
    A=inputs();base=taylor(A,3);n=np.exp(base[:,0]);truth=pd.read_csv('results/newtruth.csv')
    rows=[];channels=[]
    for k in ['C','H','state']:
        a=np.load(ROOT/f'models/tail{k}.npz');ix=[[high[m][i] for i in line] for m,line in enumerate(a['ids'])]
        B=phi(A,ix);Y=modes(grid());V=a['v6']
        for m,terms in enumerate(ix):
            for ii,t in enumerate(terms):rows.append([k,m,ii+1,label(t)])
        for tag in ['none','all','m1','s5','v5','s5v5','q_or_b','only_wall','msv','m0','m2up']:
            w=V.copy()
            for m,terms in enumerate(ix):
                for j,t in enumerate(terms):
                    if {'none':False,'all':True,'m1':m==1,'s5':t.count(3)==5,'v5':t.count(4)==5,'s5v5':max(t.count(3),t.count(4))==5,'q_or_b':min(t)<2,'only_wall':min(t)>=3,'msv':max(t)>=3,'m0':m==0,'m2up':m>=2}[tag]:w[m,j]=0.
            n=np.exp((base+vec(w,B,Y))[:,0]);u,v,h,eta,d=detail(n)
            for j in range(8):
                channels.append([k,tag,j,u[j],v[j],h[j],abs(h[j]-truth.VH[j]),.5*(abs(u[j]-truth.Vhalf[j])+abs(v[j]-truth.Vfull[j]))])
    data=pd.DataFrame(channels,columns='model deleted ray half full H errH errC'.split())
    data.to_csv('results/tail_deletion.csv',index=False)
    pd.DataFrame(rows,columns='model m rank term'.split()).to_csv('results/tail_selected.csv',index=False)
    print(data.groupby(['model','deleted']).errH.mean().unstack().round(4).T)
    assert len([f for f in (ROOT/'ref').glob('*.npz') if int(f.stem[1:])<100])==132
    for f in ('prior.sha256','extra.sha256','new.sha256'):subprocess.run(['sha256sum','--quiet','-c',f],check=True)
    print('verified manifests and count')
if __name__=='__main__':analysis()
