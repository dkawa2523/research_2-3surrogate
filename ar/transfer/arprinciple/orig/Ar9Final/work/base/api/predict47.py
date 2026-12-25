from world47 import *
from scipy.interpolate import make_interp_spline
from scipy.signal import resample
from scipy.special import factorial
from itertools import product
def fitroot(v,ii):
    z=v[:,ii];d=contrast(z)
    u=z[:,:,-1].mean(0)
    sw=u[ii.index(2)]/u[0]>(10/7)**3
    I=curr[ii]
    if sw:d=d*u/(I**2)
    return np.array([rootpoly(I,w,sw) for w in d])
@lru_cache(None)
def weights(nr,nt,nz,target):
    # Quadratic cardinal interpolation from cell centers to target radial midpoints.
    r,z,t=opdims={'X':(22,15,40),'Y':(26,18,48)}[target]
    def interp(a,b):
        return make_interp_spline((np.arange(a)+.5)/a,np.eye(a),k=2)((np.arange(b)+.5)/b)
    rb=interp(nr,r)
    i=np.arange(r+1)/r
    wr=np.diff(np.minimum(1.,2*i)**2)@rb
    wt=np.diff(i**2)@rb
    a=(np.arange(nt)+.5)/nt
    q=(np.arange(t)+.5)/t
    delta=q[:,None]-a[None,:]
    A=(np.cos(np.pi*nt*delta)+1+2*sum(np.cos(2*np.pi*u*delta) for u in range(1,nt//2)))/nt
    wa=A.reshape(8,-1,nt).mean(1)
    assert np.allclose(wa.sum(1),1)
    return wr,wt,wa
def resampled(P,target):
    nz,nr,nt=P.shape
    r,t,a=weights(nr,nt,nz,target)
    x=P[:nz//3].mean(0)
    return np.r_[a@(r@x),np.mean(t@x)]
def choose(v):
    # fixed input here is 2 placements, currents 7, 10, 17 and 9 readouts
    z=v[:3].transpose(1,0,2)
    d=contrast(z);mask=label(d)!=0
    L=z.mean(0)[:,-1];s=L[1]/L[0]>(10/7)**3
    xa=np.log(curr) if s else 1/curr
    x=xa[[0,2,4]];I=curr[[0,2,4]]
    if s:d=d*L/(I**2)
    a=[]
    for f in d[mask]:
        p=np.polyfit(x,f,2)
        r=rootpoly(I,f,s);y=np.log(r) if s else 1/r
        val=abs(np.prod(y-x)/(np.polyval(np.polyder(p),y)*(1/r if s else -1/r**2)))
        a.append([val*abs(y-xa[i]) for i in [1,3]])
    return np.sum(a,axis=0) if a else np.array([0.,0.])
def predict(job):
    h,k,g,n,mode=job
    a,c,b=prep(k,g,n,mode,'obs');tl=np.zeros((4,5))
    track=np.zeros((4,2,5));values=np.zeros((4,2,5,3,9))
    f=[];ix=[0,2,4,1,3]
    for j,row in enumerate(cases[4*h:4*h+4]):
        for i in ix:
            t=process_time()
            for p,d in enumerate(row):
                s=a[[0,2,2,1,1][i]]
                P,y=s.run(d,curr[i]);track[j,p,i]=s.trace[-1]
                values[j,p,i]=[reduce(s.op.m,P),resampled(P,'X'),resampled(P,'Y')]
                if i in [0,2,4] and mode=='pair' and n in [9,10] and g in ['W','X','F']:
                    f.append(project(np.stack([y,P]),op('F').mesh).astype('f4'))
            tl[j,i]=process_time()-t
    path=f'pred/{h}{k}{g}{n}{mode}.npz'
    np.savez(path,cost=c,beta=b,tm=tl,tr=track,V=values,fields=f)
    print(h,k,g,n,mode,round(c,3),round(c+tl[:,:].sum(),3),np.max(track),flush=True)
def jobs(h):
    return [(h,k,g,n,m) for g,n,m in [('W',10,'pair'),('X',9,'pair'),('W',10,'one'),('W',9,'pair'),('W',12,'pair'),('X',10,'pair'),('F',12,'pair'),('Z',10,'pair'),('P',10,'pair'),('S',12,'pair')] for k in range(4)]
if __name__=='__main__':
    with Pool(int(sys.argv[1]),maxtasksperchild=1) as p:
        p.map(predict,jobs(int(sys.argv[2])),chunksize=1)
