"""Search by cheap power-controlled updates. No converged 3D states in this module."""
from spec49 import *
import core48
from scipy.optimize import minimize_scalar
from propose48 import init
from confirm44 import scale_rec
G['ax49']=design.grids['ax49']=(16,12,2,7,0)
G['tiny49']=design.grids['tiny49']=(10,8,12,5,3)
exec(core48.src.replace('x[0]*=s','x[0]*=s;x[2]*=s'),vars(pw),scope:={})
adaptive=scope['solve']
def inputs(k):
    init();l=public(k);f=dict(np.load(f'design49/rec{k}.npz'))
    return l,f
def probe(k):
    l,f=inputs(k)
    b,q,c=infer2(f,l)
    print('fit',k,b,allowed(l,f['a']),q.min(),abs(q-quench(op('ax').mesh,k)).max(),flush=True)
    for g in ['ax49','tiny49','C47']:
        a,t=low(f,l,g)
        for d in ([base] if g=='ax49' else [geo[0][0],geo[2][0]]):
            out=[]
            for W in [.045,.09,.18,.36,.72,1.44]:
                t=process_time()
                i,i0,r,x,P=adaptive(a,d,W,9)
                out.append([i,r*1e3,(process_time()-t)*1e3])
            print(k,g,d.zc,np.round(np.array(out).T,5),flush=True)
if __name__=='__main__':
    with Pool(4) as pool:pool.map(probe,tests)
