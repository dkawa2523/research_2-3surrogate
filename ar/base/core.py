from lab import *
import lab
from features9 import *
from collections import deque
from pathlib import Path
A=Path('../weights');Bdir=Path('../frozen'); Ldir=Path('../logs')
t=np.load(d/'design.npz')['t']
single=t[:40]; twin=t[40:]; j0=np.where(np.load(d/'design.npz')['C'][40:,:40]<0)[1]
assert np.array_equal(twin[:,:5],single[j0,:5])
def start():
    begin()
    ph.Argon.wallmul=lambda self,mesh: lab.wall+1.2*(lab.wall-.32)*(1.-2*mesh.z[:,None,None]/.1)
def axes():
    tic=clock();start();em,fn=rs.setup(G,0.,True);rows=[];st=[]
    for i,h,P,a,D,S in axis:
        update(P,a,fn);(x,y),z=fn(media,coil(h),i,'53',tol=1e-10)
        assert max(z[1:6])<2e-7 and z[7]<2e-8
        rows.append(x[...,0]);st.append(z)
        print(i,h,P,a,x[0].max(),z[1:6],flush=True)
    np.savez(d/'nine.npz',pts=axis,X=rows,st=st,cpu=clock()-tic)
def data2d():
    f=np.load(d/'nine.npz');return bcoef(f['pts'],f['X']),float(f['cpu'])
def field(p,co):
    b=(axial_basis(p)@co).reshape(len(p),4,12,18)
    return np.broadcast_to(b[...,None],b.shape+(32,)).reshape(len(p),-1).copy()
def phys():
    em,step=rs.setup(G,0.,False);dims=(4,)+em.mesh.shape
    def call(p,X,phase,fraction=None):
        out=np.empty_like(X);old=em._circuit
        for j,(i,h,P,a,D,S) in enumerate(p):
            update(P,a,step);src=ext(G,h,D,S,phase)
            if fraction is not None:
                s0=ext(G,h,D,0.,phase)[-1]
                src=(*src[:-1],s0+fraction*(src[-1]-s0))
            em._circuit=lambda _:src;em.last=None
            f,_=step(media,coil(h),i,'53',tol=2e-8,state=X[j].reshape(dims))
            assert em.failures==0
            out[j]=f.ravel()
        em._circuit=old;em.last=None
        return out
    return call
def U(p):return basis(inputs(p),15)[:,:11]
def accelerate(W,F,Q,hist):
    y=W+F;tmp=y.copy()
    if hist:
        L=np.stack([(f-F).ravel()for _,f in hist])
        beta=np.linalg.lstsq(L@L.T,-L@F.ravel(),rcond=1e-11)[0]
        for c,(yp,_) in zip(beta,hist):tmp+=c*(yp-y)
    hist.append((y,F))
    inc=.79*(tmp-W);return W+inc/max(1.,abs(Q@inc).max()/1.2)
def train(phi,init,iters=14):
    tic=clock();start();fn=phys()
    if init:
        co,cost=data2d();X=field(single,co)
    else:
        mesh=m.getop(G).mesh
        a=mesh.particle(np.ones(mesh.shape),ph.nominal(3.).D)
        n=a/(a*mesh.v).sum()*mesh.vol;one=np.ones_like(n)
        X=np.broadcast_to(np.log(np.stack([n,one*2.2**2,one,one])),(len(single),4)+mesh.shape).copy()
        X[:,0]+=2*np.log(single[:,0,None,None,None]/16.)
        X=X.reshape(len(single),-1);cost=0.
    Q,R=np.linalg.qr(U(single));W=Q.T@X
    hist=deque(maxlen=7);logs=[]
    for it in range(1,iters+1):
        f=fn(single,Q@W,phi);delta=Q.T@f
        W=accelerate(W,delta,Q,hist)
        logs.append([it,clock()-tic,np.sqrt(np.mean(delta**2)),np.sqrt(np.mean(f**2))])
        print(*logs[-1],flush=True)
    X0=Q[j0]@W;f0=fn(single[j0],X0,phi)
    diff=fn(twin,X0,phi)-f0
    np.savez(A/f'single{phi}_{init}.npz',Wu=np.linalg.solve(R,W),X0=X0,f0=f0,diff=diff,logs=logs,c2=cost,cpu=clock()-tic)
if __name__=='__main__':
    if sys.argv[1]=='axis':axes()
    else:train(int(sys.argv[1]),int(sys.argv[2]))
