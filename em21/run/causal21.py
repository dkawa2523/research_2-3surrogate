"""Ablate only storage of the fine-grid balance, using exactly the original fine solution.
A native current ratio is an identification control, not an ML method."""
from design import *
from make import physical
from eval21 import exact
from observe21 import recover21
def reduce(c,tm):
    n=9*N;K,f=system(n,tm)
    w=physical(c,3*N);th=(w if tm else w[:3]).ravel()[1:]
    u=np.linalg.solve(np.diag(th)-1j*K,f)
    ix=np.arange(2,n-1,3)
    if tm:ix=np.r_[ix,np.arange(n,len(f),3)]
    name='tm3' if tm else 'te3';x=A[name][c]
    assert np.array_equal(x,u[ix].astype('c8'))
    # Diagnostic encoded field and current norms, two float32 values per point.
    amp=np.abs(u[ix]).astype('f4')
    j=np.abs(f[ix]+1j*K[ix]@u).astype('f4')
    v=(j/amp).astype(float)
    out=np.empty((6,N));out[:3,1:]=np.r_[0.,v[:3*N-1]].reshape(3,N)[:,1:];out[:3,0]=out[:3,1]
    out[3:]=v[3*N-1:].reshape(3,N) if tm else 2.
    return out.clip(1,18)
def one(c):
    w=physical(c)
    te=data(A,c,'te');te[3:]=2.5
    rows=[]
    alternatives={'te25':te,'teCurrent':reduce(c,False),'tmCurrent':reduce(c,True),'tm4':recover21(A['tm3'][c]),'te4':recover21(A['te3'][c],False)}
    for i in range(400+(c-4)*4,404+(c-4)*4):
        inp=inputs(i);J,b,L=inp;F=spatial.current(N,J,b)
        Y,_=exact(F,w,L)
        for k,v in alternatives.items():
            R,_=exact(F,v,L);h=power(*field(inp,v,fast))
            rows.append(dict(i=i,c=c,k=k,ref=norm(R-Y)/norm(Y),fast=norm(h-Y)/norm(Y)))
    return rows
if __name__=='__main__':
    with Pool(5) as pp:d=pd.DataFrame(sum(pp.map(one,range(4,28)),[]))
    d.to_csv('causal21.csv',index=False)
    print(d.groupby('k')[['ref','fast']].mean()*100)
    for loss in ['ref','fast']:
        f=pd.read_csv('diagnosis21.csv').pivot(index='i',columns='obs',values=loss)
        m=d.pivot(index='i',columns='k',values=loss)
        print(loss,'te25 beats tm',(m.te25<f.tm).sum(),'teCurrent wins',(m.teCurrent<m.tmCurrent).sum(),'te4 wins',(m.te4<m.tm4).sum())
