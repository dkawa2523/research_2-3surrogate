from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from path_test import *
tgt=Path('../balance')
def validate(arg):
    r=arg[:6];p=arg[6];em,fn,b=setup_case(r)
    f=solveproject(r,em,fn,b,(p,.08,1.,0.),[16])[0]
    print(r,p,f,flush=True);return [*arg[:7],*f]
if __name__=='__main__':
    jobs=pd.read_csv(tgt/'locked.csv').values.tolist()
    with mp.get_context('fork').Pool(4)as pool:
        out=pd.DataFrame(pool.map(validate,jobs,chunksize=1),columns='I H P a D S phi K J imag it residual fullres cpu'.split())
    out.to_csv(tgt/'fresh.csv',index=False)
