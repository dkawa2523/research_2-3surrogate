"""Recalculate A-B contrasts. U is a fraction. dU_pp and mean contrasts use different units."""
from pathlib import Path
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parent
z=pd.read_csv(base/'sector.csv');w=pd.read_csv(base/'wallonly.csv')
p=z[z['shift']==0].copy()
p['stage']=p['grid'];rows=[]
for label,d in pd.concat([p,w]).groupby('stage'):
 a=d[d.sign==1].set_index('t').sort_index(); b=d[d.sign==-1].set_index('t').sort_index()
 v=pd.DataFrame(dict(stage=label,U_A=100*a.Jrms,U_B=100*b.Jrms,dU_pp=100*(a.Jrms-b.Jrms),dU2=a.Jrms**2-b.Jrms**2))
 for f in ['flux','nbar','watts']:
    if np.isfinite(a[f]).all():v[f+'_pct']=200*(a[f]-b[f])/(a[f]+b[f])
 for f in ['dU_pp','dU2','nbar_pct']:
    if (v[f].abs()>1e-12).all():v['slope_'+f]=np.log2(abs(v[f]/v[f].shift(1)))
 rows.append(v)
t=pd.concat(rows);t.to_csv(base/'contrast.csv')
print(t[t.stage.isin(['M','V'])].round(7).to_string())
