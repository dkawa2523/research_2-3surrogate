"""Robustness diagnostics. Mixtures use only global fractions, never labels per case."""
from audit_stats import *
for t,s in [('clock22.csv','err22.csv'),('audit_clock.csv','audit_score.csv')]:
 d=read(t,s)
 z=pd.read_csv(t)
 z['name']=z.k+'_'+z.base+'_'+z.m.astype(str)
 scores=d.groupby('name').err.mean()
 for name,times in [('median',d.groupby('name').ms.mean()),('raw',z.groupby('name').ms.mean())]:
  a=pd.DataFrame({'ms':times,'err':scores}).dropna()
  b=a.loc['J2+_harm_7','ms']
  print(t,name,'proposed',b,a.loc['J2+_harm_7','err'],'E',a.loc['E_harm_6'].to_list(),'best mixture of E at same cost',frontier(a,'E',b))
  for m in [4,5,6]: print('budget',m,frontier(a,'E',m), frontier(a,'J2',m))
 print(d[d.name.isin(['J2+_harm_7','E_harm_6'])].groupby([d.i<d.i.mean(),'name'])[['ms','err']].mean())
