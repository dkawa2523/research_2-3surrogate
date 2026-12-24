"""Paired transfer shifts, only postprocessing from independent outputs."""
import pandas as pd,numpy as np
from pathlib import Path
out=Path('../scores')
a=pd.read_csv(out/'outputs.csv');r=pd.read_csv(out/'roots.csv')
m=a.M.values
def pairs(x):return x[128:]-x[32:96]
def events(x):return x[::2]*x[1::2]<0
def dr(y):
    l=y[y.geometry.between(2,5)];u=y[y.geometry.between(8,11)]
    return u.I.values-l.I.values
base=dr(r[r.model=='M']);t=pairs(m)
rows=[]
for (key,lim),y in r.groupby(['model','limit']):
    if key=='M':x=m
    else:x=a[key+'_'+lim].values
    q=pairs(x);e=q-t
    p=dr(y);b=abs(p-base);nz=np.isfinite(b)
    rows.append([key,lim,np.mean(abs(e)),sum(q*t>0),sum(nz),np.nanmean(b) if sum(nz) else np.nan,sum(p*base>0),np.mean(np.abs(x[128:]-m[128:])),np.mean(np.abs(x[32:96]-m[128:]))])
pd.DataFrame(rows,columns='model limit deltaJMAE correct64 matched8 deltaIMAE correctI8 twinJMAE copiedJMAE'.split()).to_csv(out/'paired.csv',index=False)
print('same-sign copy fails',sum(events(m[128:])!=events(m[32:96])),'shifts',base,'naive MAE',np.mean(abs(base)),np.mean(abs(t)))
print('ranges',min(t),max(t))
