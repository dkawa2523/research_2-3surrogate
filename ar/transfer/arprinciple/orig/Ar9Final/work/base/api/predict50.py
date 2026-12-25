"""Forecast at fixed 2D records. Does not read coupled 3D reference solutions."""
from choices50 import *
from scipy.interpolate import make_interp_spline
from functools import lru_cache
from pathlib import Path
from time import process_time
amp=np.array([8.5,10.,13.,17.])
@lru_cache(5)
def mapnt(n,N):
    u=(np.arange(n)+.5)/n;v=(np.arange(N)+.5)/N
    a=v[:,None]-u[None,:]
    return (1+sum(2*np.cos(2*pi*h*a) for h in range(1,(n+1)//2))+(0 if n%2 else np.cos(pi*n*a)))/n
@lru_cache(5)
def rad(n,N):
    return make_interp_spline((np.arange(n)+.5)/n,np.eye(n),k=2)((np.arange(N)+.5)/N)
def draw(x,m):
    assert x.shape[1]==m.nz
    a=rad(x.shape[2],m.nr)@x@mapnt(x.shape[3],m.nt).T
    if a.min()<=0:raise ValueError('nonpositive remap')
    return a
def rf(em,d,I,x):
    em.last=None
    y=em.field(*x,physics.gas,d,I)[0]
    return reduce(em.mesh,y)
def getroots(k,j,name,V,L,D):
    u=np.zeros((2,5,9))
    u[:,1:]=V
    g,a=estimate_band(u,L,D,'fold')
    _,r=estimate_band(u,L,D,'log')
    return [[k,j,s,name,a[s,3],a[s,1],a[s,2],a[s,4],a[s,5],r[s,4],r[s,5],*g[:,s]] for s in range(8)]
def trial(k,n=12,mode='all',tag='predb',group=None):
    vec=devices if group is None else group
    l,f=inputs(k);t=process_time();ca=float(f['ca']+f['ch'])
    bq=estimate(f,l,'pair'); w,_=search(build(f,l,bq,'ax49',.18),base,13)
    sol=build(f,l,bq,'C47',w);u=solve_hi(f,l,bq,sol[1],n)
    names={'all':['low','post6','post14'],'base':['low'],'post':['post14'],'post6':['post6'],'diff':['diff']}[mode]
    m6=refb.makeop(X) if mode in ('all','post6','diff') else None
    mh=refb.makeop(H) if mode in ('all','post','diff') else None
    setup=process_time()-t;nc=len(vec);L=np.zeros((nc,2));D=np.zeros((nc,2,9))
    vals={name:np.zeros((nc,2,4,9)) for name in names}
    hi=np.zeros((nc,2,4));rows=[];times=np.zeros(5)
    for j,ds in enumerate(vec):
        for p,d in enumerate(ds):
            tt=process_time()
            i,i0,r,x,P=power(sol,d,w,7)
            L[j,p]=i;D[j,p]=resampled(P,'X');times[0]+=process_time()-tt
            for a,I in enumerate(amp):
                ti=process_time()
                step=u[int(a>=2)];y,b=step.run(d,I);hi[j,p,a]=step.trace[-1]
                low=resampled(y,'X')
                times[1]+=process_time()-ti
                if mode!='base':
                    ti=process_time()
                    v=draw(step.last_x[:2],(mh or m6).mesh)
                    if m6:co=rf(m6,d,I,v)
                    times[2]+=process_time()-ti
                    ti=process_time()
                    if mh:rich=rf(mh,d,I,v)
                    times[3]+=process_time()-ti
                if False:
                    a0=np.broadcast_to(v.mean(-1,keepdims=True),v.shape)
                    mean=low+rf(mh,d,I,a0)-rf(m6,d,I,a0)
                    a1=remap(f['h'],Mesh(X[0],X[1],1))[:2].copy()
                    a1[0]*=(I/7.5)**2
                    x2=np.broadcast_to(a1,v.shape)
                    frozen=low+rf(mh,d,I,x2)-rf(m6,d,I,x2)
                for key in names:
                    vals[key][j,p,a]={'low':lambda:low,'post14':lambda:rich,'post6':lambda:co,'diff':lambda:low+rich-co,'mean':lambda:mean,'frozen':lambda:frozen}[key]()
        if np.isfinite(vals[names[0]][j]).all() and max(L[j])<7:
            ti=process_time()
            for name in names:rows+=getroots(k,j,name,vals[name][j],L[j],D[j])
            times[4]+=process_time()-ti
    cpu=process_time()-t+ca
    print('medium',k,n,mode,'cpu',round(cpu,3),'setup',round(setup,3),'steps',times.round(3),'low',L.max(1),'W',w,'resid',hi.max(),flush=True)
    prefix=f'{tag}/b{k}_{mode}{n}'
    np.savez(prefix+'.npz',L=L,D=D,W=w,hi=hi,ca=ca,setup=setup,cpu=cpu,times=times,**vals)
    df=pd.DataFrame(rows,columns='k j s method label d7 d17 nf fold nr root p0 p1'.split())
    df.to_csv(prefix+'.csv',index=False)
    print(df.query('label!=0').groupby('method').agg({'label':'size','nf':'sum','nr':'sum'}),flush=True)
    return cpu
def axis(k):
    setup(k)
    l,f=inputs(k);n,T,P,u=f['h'];em=op('ax')
    j=em.field(n,T,physics.gas,base,7.5)[2]
    rho=me*(physics.gas.collision(T)+1j*omega)/(physics.scale*e**2*n)
    y=np.sqrt(.5*em.mesh.v*rho.real)*j
    np.testing.assert_allclose(abs(y)**2,em.mesh.v*P,rtol=1e-7)
    return y.ravel()/np.linalg.norm(y)
def metrics():
    a=pd.read_csv('pre/used.csv').set_index('k')
    basey=axis(13);items=[]
    for k in a.index.astype(int):
        y=axis(k);v=a.loc[k]
        aa=np.dot(abs(y),abs(basey));c=abs(np.vdot(y,basey))
        items.append([k,v.remain,abs(np.log(v.remain/a.loc[13].remain)),np.linalg.norm(abs(y)-abs(basey)),np.sqrt(max(0,1-c*c)),np.sqrt(max(0,aa*aa-c*c)),abs(np.arctan(v.nu_over_omega)-np.arctan(a.loc[13].nu_over_omega))])
    q=pd.DataFrame(items,columns='k remain screen magnitude complex phase angle'.split())
    q.to_csv('pre/diagnostics.csv',index=False);print(q.round(5),flush=True)
def calculate(job):
    k,n,order=job
    setup(k)
    G['C47']=design.grids['C47']=(18,15,24,7,order)
    trial(k,n,'all' if order==6 else 'base',tag='pre',group=[devices[j] for j in js])
if __name__=='__main__':
    metrics()
    with Pool(4,maxtasksperchild=1) as pl:
        pl.map(calculate,[(k,12,6) for k in ks]+[(k,10,10) for k in ks],chunksize=1)
