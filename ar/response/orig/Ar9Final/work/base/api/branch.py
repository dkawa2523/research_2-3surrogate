"""Post hoc power continuation to diagnose loss of a positive branch at imposed current.
Because the RF problem is linear in drive at fixed n,T, replace I by sqrt(W / W(1)).
No modification to the kinetics. Only F. No branch uniqueness or stability assumed."""
from margin43 import *
from multiprocessing import Pool
import inspect,physics
src=inspect.getsource(physics.compute).replace('relax=.79','relax=.79,target=None')
src=src.replace('I/16.', 'np.sqrt(target/280.)')
src=src.replace('        D,K,W=transport', '''        ratio=np.sqrt(target/np.sum(P*m.v))
        P*=ratio**2;pin*=ratio**2;pr*=ratio**2
        D,K,W=transport''')
src=src.replace('if power<.25:break','if power<1e-8:break').replace('T.max(),n.max()]','T.max(),n.max(),ratio*I]')
space={};exec(src,vars(physics),space)
def run(key):
    grid,k,lawid=key
    t=newlaw(grid) if lawid=='spatial' else infer(np.load('margin/prior.npz')['X'][2:])
    out=[]
    for w in [.001,.01,.1,.3,.6,1.,1.5,2.,3.,4.,6.,10.,20.]:
        try:
            x,b=space['compute'](t,items[5][1][k],6.,grid,target=w)
            em=op(grid)
            p=em.field(x[0],x[1],gas,items[5][1][k],b[-1])[0]
            out.append([*key,w,b[-1],max(b[1:6]),abs((em.mesh.v*p).sum()/w-1),b[0]])
        except (ArithmeticError,RuntimeError,ValueError,AssertionError):out.append([*key,w,*([np.nan]*4)])
    print(key,[round(r[4],4) for r in out],flush=True)
    return out
if __name__=='__main__':
    with Pool(6) as p:
        res=p.map(run,product(['F','X'],range(2),['spatial','fit']))
    t=pd.DataFrame(sum(res,[]),columns='grid ring law W I res err it'.split())
    t.to_csv('margin/branch.csv',index=False)
