"""Reanalyse the projected stationary equations."""
import pandas as pd,numpy as np
from pathlib import Path
from itertools import product
def dist(n):
    return min(2*abs(a)+abs(b)+abs(c) for a,b,c in product(range(-12,13),repeat=3) if (a+2*b+3*c-n)%32==0)
def slope(x,y):
    return np.polyfit(np.log(x),np.log(np.abs(y)),1)[0]
def main():
    d=[dist(i)for i in range(32)]
    pred={k:min(d[m]+d[(1-m)%32]for m in range(k+1,32-k))for k in range(2,7)}
    assert list(pred.values())==[2,3,4,4,5]
    f=pd.concat([pd.read_csv(i,float_precision='round_trip')for i in sorted(Path('physics').glob('*.csv'))])
    assert len(f)==115 and f.residual.max()<2e-12
    z=f.pivot(index=['eps','amp3','amp4','K'],columns='phase',values='J')
    print('coupled',len(f),'max residual',f.residual.max(),'CPU',f.cpu.sum())
    for p in [0,45,90]:
        a=np.load(f'raw/v{p}_7.npz')
        assert np.allclose(a['points'][4],[11.5,30.65,3.02,.331,46.58,3.8])
        print('crosscheck full',p,z.loc[(.08,1.,0.,16),p]-a['J'][4].real)
    y=z.reset_index()
    for p in [0,45,90]:
        y[str(p)]=y.apply(lambda r:r[p]-z.loc[(r.eps,r.amp3,r.amp4,16),p],axis=1)
    y=y[['eps','amp3','amp4','K','0','45','90']].copy()
    y['even']=(y['0']+y['90'])/2;y['odd']=(y['0']-y['90'])/2
    y=y[y.K!=16];y.to_csv('scores/path.csv',index=False)
    r=[];amp=[]
    for k,v in pred.items():
        t=y[(y.amp4==0)&(y.amp3==1)&(y.K==k)]
        s=t[(t.eps<=.08)&(t.eps>=.04)]
        key='even' if v%2==0 else 'odd'
        a=t[t.eps<=.08]
        r.append([k,v,slope(s.eps,s[key]),slope(a.eps,a[key]),slope(a.eps,a['0']),v+v%2,slope(s.eps,s['45']),slope(a.eps,a['45']),slope(a.eps,a['90'])])
        if k in (3,5,6):
            for eps in (.02,.04):
                x=y[(y.amp4==0)&(y.eps==eps)&(y.K==k)].set_index('amp3')
                amp.append([k,eps,key,.5 if k==3 else .125,x.loc[.5,key]/x.loc[1.,key]])
    r=pd.DataFrame(r,columns='K expected order order_all raw0 expected45 diag45 diag45_all raw90'.split());print(r.round(4));r.to_csv('scores/orders.csv',index=False)
    a=pd.DataFrame(amp,columns='K eps part predict measured'.split());print(a);a.to_csv('scores/amplitude.csv',index=False)
    q=y[(y.amp4==1)&(y.K==3)];print('fourth harmonic',q['0'].to_list(),slope(q.eps,q['0']))
    print('strong',y[(y.K==3)&(y.amp3==1)&(y.amp4==0)].to_string(index=False))
    if len(list(Path('cross').glob('*.csv')))==6:
        t=pd.concat([pd.read_csv(i) for i in sorted(Path('cross').glob('*.csv'))])
        t=t.sort_values(['phase','eps','K'])
        z=t.pivot(index=['phase','eps'],columns='K',values='I')
        print('Brent',int(t.calls.sum()),t.cpu.sum(),t.res.max(),t.J.abs().max())
        a=z.subtract(z[16],axis=0)*1e3;print(a.round(6))
        for p in (0,45):
            for k in (3,4):print(p,k,slope(a.loc[p].index,a.loc[p,k]))
        t.to_csv('scores/roots.csv',index=False);a.to_csv('scores/root_error.csv')
if __name__=='__main__':main()
