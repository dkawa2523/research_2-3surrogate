from pathlib import Path
import numpy as np,pandas as pd,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from use import predict
def transform(c,phi):
    return c.real - c.imag*np.exp(-2j*np.deg2rad(phi))
def proj(q,p,k='K4'):
    return transform(predict(q,45,plan=k,aux='self',limit='coeff'),p)
def grid(s):
    return np.array([(i,30.9,3.07,.326,46.65,s) for i in np.arange(7.5,16.,1.)])
def root(j):
    z=j.real;x=grid(0)[:,0];u=np.flatnonzero(np.signbit(z[1:])!=np.signbit(z[:-1]))
    if len(u)!=1:return np.nan
    a=u[0];return x[a]-z[a]/(z[a+1]-z[a])
def freeze():
    z=[]
    for p in (21,63):
        for s in (0.,3.65):
            x=grid(s);v=proj(x,p)
            print(p,s,root(v))
            z.extend([(*r,p,h.real,h.imag)for r,h in zip(x,v)])
    pd.DataFrame(z,columns='I H P a D S phi J imag'.split()).to_csv(here/'locked.csv',index=False)
if __name__=='__main__':freeze()
