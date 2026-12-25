"""Holdout 2, four structures. No high-fidelity steady state here."""
from select47 import *
from independent.rfpoly import Poly
from scipy.fft import rfft,irfft
G['C47']=design.grids['C47']=(18,15,24,7,6)
KM=[0,3]
grids=[('C47',10),('C47',12),('X',9)]
@lru_cache(None)
def matrices(r0,t0):
    if t0==40 and r0==22:return np.eye(22),np.eye(40)
    # Smooth ne and Te are scalar fields, periodic in azimuth.
    r=make_interp_spline((np.arange(r0)+.5)/r0,np.eye(r0),k=2)((np.arange(22)+.5)/22)
    y=(np.arange(40)+.5)/40
    x=(np.arange(t0)+.5)/t0
    d=y[:,None]-x[None,:]
    a=(1+np.cos(np.pi*t0*d)+2*sum(np.cos(2*np.pi*i*d) for i in range(1,t0//2)))/t0
    return r,a
def liftstate(u):
    nz,nr,nt=u[0].shape
    r,a=matrices(nr,nt)
    return (r@u[:2])@a.T
def produce(job):
    k,g,n=job
    start=process_time()
    s,c,b=prep(k,g,n,'pair','obs')
    x=process_time()
    mx=op('X');m=mx.mesh;costx=process_time()-x
    x=process_time();mp=Poly(m,10,6,8);costp=process_time()-x
    V=np.empty((4,2,5,4,9));tm=np.zeros((4,5,3));maps=[]
    for j,row in enumerate(cases[4:]):
        for i in [0,2,4,1,3]:
            for p,d in enumerate(row):
                I=curr[i];a=s[[0,2,2,1,1][i]]
                start=process_time()
                P,y=a.run(d,I)
                z=V[j,p,i];z[0]=reduce(a.op.m,P);z[1]=resampled(P,'X')
                t=process_time();tm[j,i,0]+=t-start
                nv,T=liftstate(a.last_x)
                assert min(nv.min(),T.min())>0
                t1=process_time();extra=t1-t
                fields=[nv]
                for r,em in enumerate([mx,mp]):
                    st=process_time();em.last=None
                    w=em.field(nv,T,gas,d,I)[0];z[r+2]=reduce(m,w)
                    tm[j,i,r+1]+=process_time()-st+extra
                    fields.append(w)
                if i in [0,2,4] and g=='C47' and n==10:
                    maps.append(np.array(fields,dtype='f4'))
    print(job,'setup',c,costx,costp,'times',tm.sum((0,1)),flush=True)
    np.savez(f'cross/out{k}{g}{n}.npz',V=V,c=c,cx=costx,cp=costp,tm=tm,maps=maps)
def forecasts():
    rows=[]
    for k,(g,n) in product(KM,grids):
        u=np.load(f'cross/out{k}{g}{n}.npz')
        V=u['V'];tm=u['tm']
        for method,ix in [('raw',0),('read',1),('Xphys',2),('Pphys',3),('diff',4)]:
            z=V[:,:,:,ix,:].copy() if ix<4 else V[:,:,:,1,:]+V[:,:,:,3,:]-V[:,:,:,2,:]
            for name in ['low','high','local','global4','five']:
                t=process_time()
                L=[1]*4 if name=='low' else [2]*4 if name=='high' else [3]*4 if name=='five' else rule(z)[1 if name=='local' else 2]
                R=np.stack([fitroot(v,idxs[q]) for q,v in zip(L,z)])
                T=label(contrast(z))
                dt=process_time()-t
                q=np.array([tm[j,idxs[i]].sum(0) for j,i in enumerate(L)]).sum(0)
                cost=u['c']+q[0]+dt+(u['cx']+q[1] if ix in [2,4] else 0)+(u['cp']+q[2] if ix in [3,4] else 0)
                for j,b in np.ndindex((4,8)):
                    rows.append([k,j,b,g,n,method,name,cost,int(L[j]),R[j,b],int(T[j,b])])
    x=pd.DataFrame(rows,columns='k j s grid n method scheme cost ix pred lab'.split());x.to_csv('cross/forecast.csv',index=False)
if __name__=='__main__':
    if 'predict' in sys.argv:
        with Pool(2,maxtasksperchild=1) as pl:pl.map(produce,[(k,g,n) for g,n in grids for k in KM],chunksize=1)
    forecasts()
