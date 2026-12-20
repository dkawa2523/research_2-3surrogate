"""Offline checks on distributed results. Run in the root of this archive."""
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib
f=Path('rd/data')
for name in ['seal.txt','stream_sha.txt']:
    for l in (f/name).read_text().splitlines():
        a,k=l.split()
        assert hashlib.sha256((Path('rd')/k).read_bytes()).hexdigest()==a, k
r=pd.read_csv(f/'output.csv.gz')
assert len(r)==5400 and r.pair.nunique()==1080 and min(r.verified-r.bound)>-1e-10
q=r.query('target=="mask" and kind=="all" and eps==1.e-6 and depth==31 and d==8')
assert len(q)==24
b=q[['bound','verified','surface']].median().values*100
assert np.allclose(b,[2.3103,5.9694,.00471],atol=.0001)
print("mask lower (%), 3D pair lower (%), surface lower (%)",b)
a=pd.read_csv(f/'cert.csv')
assert len(a)==216 and -1e-10<=a.gap.min() and a.gap.max()<.00247
d=pd.read_csv(f/'direct.csv')
assert len(d)==2 and d.abs_gap.max()<1.e-10
z=pd.read_csv(f/'stream.csv.gz').query('target=="mask" and b==31')
assert len(z)==1728
t=z.query('tol==1.e-6').groupby('method').hit.sum()
assert t.to_dict()==dict(third_late=2,third_early=44,flux_late=65,flux_early=72,material=72,all_ls=44)
assert z.query('tol==1.e-8 and method=="third_early"').hit.sum()==72
m=pd.read_csv(f/'bounded.csv')
assert m.query('tol==1.e-6').hit.sum()==44 and m.same_coeff.all()
print("deep targets within 1% out of 72",t.to_dict())
h=pd.read_csv('heat/measured.csv')
r=pd.read_csv('v14/pack/data/robust.csv').query('method=="integralNN"')
q=h.query('method=="fit47"').merge(r,on=['family','seed','task','b','type'])
assert len(q)==240 and abs(q.error_x-q.error_y).max()<1.e-11
v=h.query('task=="hidden"').groupby('method').error.median()*100
assert np.isclose(v['fit47'],.00232255) and np.isclose(v['KRR256'],.179415)
print('median hidden interface (%)',v.to_dict())
print('OK')
