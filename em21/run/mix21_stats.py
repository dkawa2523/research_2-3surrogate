"""Report numbers from mix21.csv. Gap units before multiplication by 100."""
import pandas as pd
import numpy as np
D=pd.read_csv('mix21.csv')
A=pd.read_csv('mix21_audit.csv')
keys=['Z','P','total','half','left','profile','P_fixed','abs_Z']
for relation in ['delta==eta','eta==0','delta==0','delta==.25']:
    table=D.query(relation).query('eta+delta>0').groupby(['phi_pi','eta','delta'])[keys].mean()
    print(relation)
    for ph,g in table.groupby('phi_pi'):
        print(ph,np.round(np.log(g.iloc[1]/g.iloc[0]).values/np.log(4),4))
    print((table.loc[0]*100).to_string())
for real in [True,False]:
    w=D[(D.phi_pi==.5)&(D.real_source==real)]
    print('Quadrature, real sources',real)
    for label in ['P','total','half','left','profile']:
        a=w[['omit_'+label+'_'+sign for sign in ['pos','neg']]]
        b=w[(w.eta==.25)&(w.delta==.25)][a.columns]
        print(label,'max%',a.max().max()*100,'mean@.25%',b.mean().mean()*100)
print('zero eta world diff normalized max')
print(D[D.eta==0][['cross_P_norm','cross_profile_norm','cross_total_norm','cross_half_norm','cross_left_norm']].max())
print('eta=delta=.25, minima/maxima')
print(D.query('delta==eta and delta==.25').groupby('phi_pi')[keys].mean()*100)
print('ratio extreme')
for key in ['P','total','profile']:
    t=D[D.delta>0].pivot(index=['i','eta','delta'],columns='phi_pi',values=key)
    o=t[t.max(axis=1).gt(.001)]
    print(key,o.loc[(o.max(axis=1)/o.min(axis=1)).idxmax()]*100)
print('max balance, residual, superposition')
print(A[['res','balance','linear']].max())
for relation in ('delta==eta','delta==0','eta==0'):
    t=D.query(relation).query('eta+delta>0').groupby(['phi_pi','eta','delta'])[['err_z0','err_z1','err_map0','err_map1']].mean()
    print(relation)
    for ph,g in t.groupby('phi_pi'):print(ph,np.round(np.log(g.iloc[1]/g.iloc[0]).values/np.log(4),4))
    print((t.loc[0]*100).to_string())
print('negative profiles counts',D.query('min_z<0').groupby('eta').size())
print('base error',D.query('eta+delta==0')[['err_z1','err_map1']].max())
