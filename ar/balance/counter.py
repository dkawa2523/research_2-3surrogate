from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from path_test import *
folder=Path('../balance')
def run(args):
    p,e=args
    row=cases[0];em,fn,b=setup_case(row)
    # phase factor exp(4 i phi) equals +1,-1,+1 at 0,45,90
    f=solveproject(row,em,fn,b,(p,e,1.,-1 if p==45 else 1),[16])[0]
    print(p,e,f,flush=True)
    return [p,e,*f]
if __name__=='__main__':
    with mp.get_context('fork').Pool(3)as pool:
        a=pd.DataFrame(pool.map(run,product([45,90],[.02,.04,.08])),columns='phase eps K J imag it residual fullres cpu'.split())
    f=pd.concat([pd.read_csv(z,float_precision='round_trip')for z in Path('../physics').glob('*.csv')])
    old=f.query('K==16 & amp4==1 & phase==0')[list(a.columns)]
    g=pd.concat([a,old]);g.to_csv(folder/'fourth.csv',index=False)
    y=g.pivot(index='eps',columns='phase',values='J'); y['Q']=a.query('phase==45').set_index('eps').imag
    y['one0']=y[45]-y.Q;y['one90']=y[45]+y.Q;y['two90']=2*y[45]-y[0]
    y['E0']=y.one0-y[0];y['E90']=y.one90-y[90];y['E2']=y.two90-y[90]
    y.to_csv(folder/'fourth_summary.csv')
    print((y*1e6).to_string());print(np.polyfit(np.log(y.index.to_numpy()),np.log(abs(y)),1)[0])
