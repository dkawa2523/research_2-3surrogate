"""Trained tensor Chebyshev interpolant of log fields on the axisymmetric family. No 3D data."""
from mxplan import *
from scipy.interpolate import BarycentricInterpolator
def nodes(k):return np.array([0.])if k==1 else -np.cos(np.linspace(0.,np.pi,k))
def coords(n,l):
    return np.array(list(product(11+3*nodes(n),31+8*nodes(l))))
def interpolation(u,xi):
    if len(xi)==1:return np.ones((len(u),1))
    return BarycentricInterpolator(xi,np.eye(len(xi)),rng=0)(u)
def basis(pts,n,l):
    x=interpolation((pts[:,0]-11)/3,nodes(n))
    z=interpolation((pts[:,1]-31)/8,nodes(l))
    return (x[:,:,None]*z[:,None,:]).reshape(len(pts),-1)
def learn(n,l):
    tic=time.process_time()
    ax,solve=rs.setup(G,0.,True)
    logs=[];states=[];press=[]
    for i,h in coords(n,l):
        (x,P),s=solve(media,coil(h),i,'53',tol=1e-10)
        x=x.copy();x[0]-=2*np.log(i/11.)
        states.append(x[...,0]);press.append(P[...,0]);logs.append(s)
    states=np.stack(states)
    cost=time.process_time()-tic
    print(n,l,len(logs),cost,flush=True)
    np.savez(d/f'ax{n}_{l}.npz',cost=cost,w=states,P=press,status=logs,coord=coords(n,l))
def predict(pts,n,l,w):
    x=(basis(pts,n,l)@w.reshape(n*l,-1)).reshape(len(pts),*w.shape[1:])
    x[:,0]+=2*np.log(pts[:,0,None,None]/11.)
    return x
if __name__=='__main__':
    for n,l in [(1,1),(3,3),(9,1),(5,1),(5,5),(10,10)]:learn(n,l)
