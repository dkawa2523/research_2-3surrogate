"""Independent converged fields for a subset of the new test geometry."""
from fresh import *
import path_test as pt
def field(arg):
    r=arg[:6];p=arg[6];em,fn,b=setup_case(r)
    cache=[]
    def remember(x,ph):
        cache.append(x.copy());return J(x,ph)
    pt.J=remember
    f=pt.solveproject(r,em,fn,b,(p,.08,1.,0.),[16])[0]
    print(r,p,f,flush=True);return cache[-1].reshape(4,12,18,32),f
if __name__=='__main__':
    b=pd.concat([pd.read_csv(tgt/s)for s in ('fresh.csv','audit.csv')])
    sub=b[b.I.isin([7.5,11.5,15.5])].sort_values(['phi','S','I'])
    assert len(sub)==18
    with mp.get_context('fork').Pool(4)as pool:
        data=pool.map(field,sub.values.tolist(),chunksize=1)
    assert abs(np.array([v[1][1]for v in data])-sub.J.values).max()<1e-12
    np.savez_compressed(tgt/'volume.npz',X=np.array([v[0]for v in data]),pts=sub.values[:,:7])
