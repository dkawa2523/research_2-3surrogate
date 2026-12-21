import numpy as np,pandas as pd
t=pd.read_csv('out.csv')
z=pd.read_csv('pre.csv')
m=t[t.M==5]
keys='velocity err_u flow pressure half fraction err_Q'.split()
a=m.groupby(['case','eta'])[keys].mean()
s=np.log2(a.xs(1/64,level=1)/a.xs(1/128,level=1))
print(s.mask(a.xs(1/128,level=1)<1e-12).round(5).to_string())
print('Main-grid percentage')
print((m.groupby('eta')[keys].mean()*100).to_string())
print('Grid comparison at 1/4')
print((t[t.eta==.25].groupby('M')[keys].mean()*100).to_string())
print(z[z.M==5][['transverse','radial','swirl']].agg(['min','max']))
print(t[['residual','conjugacy','divBasis']].max())
