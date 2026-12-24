"""Exploratory off-manifold physics. 24 ordinary points plus four matched pairs, same rank & update count."""
import mxfit as f
from mxplan import *
def configure():
    # 8 corners are first in q1. Select alternating corners (affinely independent).
    paired=[j*2+k for j in (0,3,5,6)for k in (0,1)]
    tr=train.copy();tr[48:]=train[paired];tr[48:,3]=4.
    C=np.eye(len(tr));C[np.arange(48,56),paired]=-1.
    return tr,C
def pairfeat(pts):
    i,h,q,s,p=pts.T
    x=(i-11)/3;y=(h-31)/8;z=(q-46)/5
    f=np.c_[np.ones_like(x),x,y,z,x*x,y*y,z*z,x*y,x*z,y*z,x*z*z,y*z*z]
    a=np.c_[f,(s[:,None]/4.)**2*f[:,:4]]
    return np.c_[a*(p==0)[:,None],a*(p==90)[:,None]]
if __name__=='__main__':
    import inspect
    tr,C=configure();f.train=tr
    s=inspect.getsource(f.runfit)
    s=s.replace('Q,R=np.linalg.qr(P)','Qo,R=np.linalg.qr(C@P);Q=np.linalg.solve(R.T,P.T).T;project=Qo.T@C')
    s=s.replace('prj=Q.T@X','prj=project@X').replace('delta=Q.T@F','delta=project@F')
    scope=vars(f).copy();scope['C']=C
    exec(s,scope)
    scope['runfit'](sys.argv[1])
