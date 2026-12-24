from core import *
from itertools import combinations
from scipy.linalg import null_space
import optimal,json
L=.5*np.log(15.5/7.5);gm=np.sqrt(7.5*15.5)
def z4(p):
    u=(p[:,:4]-mid[:4])/half[:4];u[:,0]=np.log(p[:,0]/gm)/L
    return u
def physpts(z):
    p=mid+half*np.c_[z,np.zeros((len(z),2))];p[:,0]=gm*np.exp(L*z[:,0]);return p
def prior_g():
    # Approximate on-axis field of a circular loop. d log B^2 / dH from four loops.
    r=np.array([31.,48.,65.,82.]);h=31.
    w=r*r/(r*r+h*h)**1.5
    dh=-6*h*5*np.average(1/(r*r+h*h),weights=w)
    nu=material(np.broadcast_to(np.array([0.,2*np.log(2.5),0.,0.])[None,:,None,None],(1,4,1,1)),np.array([3.]))[2].item()
    g=np.array([2*L,dh,(1-nu**2)/(1+nu**2)/6,-.1/.32])
    return g/np.linalg.norm(g)
def rot(g):
    u=g-np.eye(4)[0];H=np.eye(4)-2*np.outer(u,u)/(u@u)
    v=H/abs(H).max(1)[:,None];return np.vstack([np.zeros(4),v,-v])
def gd(g):
    grid=np.array(list(product([-1.,-.5,0.,.5,1.],repeat=4)))
    X=np.c_[np.ones(len(grid)),grid,grid*(grid@g)[:,None]]
    ids=optimal._start(X)
    for _ in range(100):
        val,gain=optimal._score(X,ids,'D9')
        if gain.max()<1.e-9:break
        i,j=np.unravel_index(gain.argmax(),gain.shape);ids[j]=i
    assert gain.max()<1e-9
    return grid[ids]
def plan(key):
    if key=='old':return axis.copy()
    if key=='star':z=np.vstack([np.zeros(4),np.eye(4),-np.eye(4)])
    elif key=='rotate':z=rot(prior_g())
    elif key=='tiltD':z=gd(prior_g())
    elif key=='flip':z=optimal.get('D')*np.array([1,1,1,-1])
    elif key=='half':
        q=np.array(list(product([-1.,1.],repeat=4)));z=np.r_[np.zeros((1,4)),q[q.prod(1)==1]]
    else:z=optimal.get(key)
    return physpts(z)
def Xmat(z):
    # min Frobenius norm Hessian among exact interpolants
    h=np.column_stack([np.sqrt(2)*z[:,i]*z[:,j] for i,j in combinations(range(4),2)])
    return np.c_[np.ones(len(z)),z,z*z,h]
def coef(p,X):
    M=Xmat(z4(p));B,C=M[:,:5],M[:,5:];P=null_space(B.T).T
    assert np.linalg.matrix_rank(B)==5 and np.linalg.matrix_rank(P@C)==4
    H=np.linalg.pinv(P@C)@P
    return np.r_[np.linalg.pinv(B)@(np.eye(9)-C@H),H]@X.reshape(9,-1)
def run():
    start();em,fn=rs.setup(G,0.,True)
    for key in ['old','rotate','D','D9','tiltD','star','half','flip','I']:
        tic=clock();p=plan(key);choose=clock()-tic;rows=[];st=[]
        print(key,z4(p).round(3),flush=True)
        if key=='I' and np.array_equal(p,plan('D')):
            f=np.load(d/'D.npz');np.savez(d/'I.npz',**{**dict(f),'choose':choose});continue
        tic=clock()
        for i,h,P,a,D,S in p:
            update(P,a,fn);(x,y),z=fn(media,coil(h),i,'53',tol=1e-10)
            assert max(z[1:6])<2e-7 and z[7]<2e-8
            rows.append(x[...,0]);st.append(z)
        co=coef(p,np.array(rows));cpu=clock()-tic
        err=abs(Xmat(z4(p))@co-np.array(rows).reshape(9,-1)).max()
        assert err<1e-9
        np.savez(d/f'{key}.npz',pts=p,X=rows,st=st,cpu=cpu,choose=choose,co=co)
        print('done',key,choose,cpu,err,flush=True)
if __name__=='__main__':print(prior_g());run()
