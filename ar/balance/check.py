"""Run from ArPrinciple/base after . env.sh, with this script at ../balance/check.py"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from path_test import *
def calibrate():
 f=pd.concat([pd.read_csv(z,float_precision='round_trip') for z in Path('../physics').glob('*.csv')])
 a=f.query("K==16 & amp4==0 & (phase==0|phase==90)").groupby(['eps','amp3']).J.mean().unstack()
 s=a.div(a.index**2,axis=0).iloc[:2].copy()
 assert np.allclose(s.index,[.02,.04])
 s['direct']=2*s[.5]-s[1];s['mix']=2*(s[1]-s[.5]);s['vc']=-s.direct/s.mix
 b=(4*s.iloc[0]-s.iloc[1])/3; v=-b.direct/b.mix
 print(s,b,v,flush=True)
 return v
def one(args):
 p,e,v=args
 row=cases[0];em,fn,b=setup_case(row)
 f=solveproject(row,em,fn,b,(p,e,v,0.),[16])
 print(p,e,v,f[0],flush=True)
 return [p,e,v,*f[0]]
if __name__=='__main__':
 v=calibrate();jobs=list(product([0,45,90],[.01,.02,.04,.08],[v]))
 with mp.get_context('fork').Pool(3)as pool:
    out=pd.DataFrame(pool.map(one,jobs),columns='phase eps v K J imag it residual fullres cpu'.split())
 out.to_csv('../balance/test.csv',index=False)
 y=out.pivot(index='eps',columns='phase',values='J');print(y);print(np.log2(np.abs(y/y.shift())))
