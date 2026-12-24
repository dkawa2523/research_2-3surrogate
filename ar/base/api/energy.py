"""Independent audit. Save final state in an instrumented copy of the already frozen update, not used to tune predictions."""
from margin43 import *
from closure import zlocal
from multiprocessing import Pool
import inspect,textwrap
import correct
s=textwrap.dedent(inspect.getsource(correct.Correct.run))
s=s.replace('return np.stack([P,x[0]])','self.last_x=x;return np.stack([P,x[0]])')
ns={};exec(s,vars(correct),ns)
class Audit(Chord):
    run=ns['run']
def critical(m,t,n,T,u,P):
    v=m.v
    w=transport(m,T,gas)[2]*n
    A=15.76
    W=(P*v).sum()/(e*scale)
    S,loss,_=rates(gas,T,n,u)
    # Direct electron energy and population balance, integrated. Test on learned local closure.
    L1=np.sum(v*loss+escape*T*w)
    rN=abs(w.sum()-np.sum(v*S))/np.sum(v*S)
    return (abs(W-L1)/W,rN)
def solvejob(j):
    X=np.load('margin/prior.npz')['X']
    t=infer(X[2:])
    geo,ds=items[j];row=[]
    ops=[Audit(scale_rec(X[2],h/7.5),t,12) for h in (4.6,13.,7.5)]
    frozen=np.load('margin/scale.npz')['V']
    for k,d in enumerate(ds):
        for ii,I in enumerate(currents):
            b=ops[anchor(4 if geo else 0,I)]
            p,_=b.run(d,I)
            m=b.op.m
            r=critical(m,t,*b.last_x,p)
            z=reduce(m,p)
            assert np.allclose(z,frozen[j,k,ii],rtol=1e-9)
            row.append([j,k,I,*r,b.trace[-1],(m.v*p).sum()])
    return row
if __name__=='__main__':
    with Pool(4) as pl:
        rr=pl.map(solvejob,range(16))
    t=pd.DataFrame(sum(rr,[]),columns='j k I energy particles update P'.split())
    t.to_csv('margin/balance.csv',index=False)
    print(t.nlargest(10,'energy').to_string(index=False))
    print(t.nlargest(10,'particles').to_string(index=False))
    print(t.median())
