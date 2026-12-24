"""Mechanistic test on converged projected equations, not an inference method."""
from exam import *
import mxplan
import functools
dest=Path('../physics')
cases=[(11.5,30.65,3.02,.331,46.58,3.8),(10.5,28.15,2.71,.252,45.18,0.)]
widths=[16,6,5,4,3,2]
@functools.lru_cache(None)
def projection(k):
    th=(np.arange(32)+.5)*2*np.pi/32
    if k==16:return np.eye(32)
    T=np.stack([np.ones(32)/np.sqrt(32)]+[f(m*th)/4 for m in range(1,k+1)for f in (np.cos,np.sin)],axis=1)
    return T@T.T
def setting(h,q,s,p,eps,frac,extra):
    mxplan.e=eps;mxplan.ext.cache_clear()
    src=mxplan.ext(G,h,q,s,p);em=m.getop(G)
    w=src[-1].copy().reshape(em.nh,em.mesh.nz,-1)
    w[5:7]*=frac
    if extra:
        f=perm(em,sum(.5*em.loop(.07,float(t)*.001,.020,0.) for t in [q-s,q+s]))
        w[7]+=180.*eps*extra*f[7]
    return (*src[:-1],w.ravel())
def setup_case(row):
    i,h,P,a,D,s=row
    start();_,ax=rs.setup(G,0.,True);update(P,a,ax)
    (x,y),z=ax(media,coil(h),i,'53',tol=1.e-11)
    em,fn=rs.setup(G,0.,False);update(P,a,fn)
    return em,fn,np.broadcast_to(x, (4,12,18,32)).copy()
def solveproject(row,em,fn,b,config,ks=None,tol=2.e-12):
    i,h,P,a,D,s=row
    phase,eps,frac,extra=config
    src=setting(h,D,s,phase,eps,frac,extra)
    old=em._circuit;em._circuit=lambda _:src;em.last=None
    rows=[]; x0=b
    try:
        for k in ks or widths:
            tic=clock();M=projection(k)
            x=(x0@M).reshape(1,-1);hist=deque(maxlen=7)
            for it in range(1,71):
                em.last=None
                f,_=fn(media,coil(h),i,'53',tol=3.e-12,state=x.reshape(4,12,18,32))
                assert em.failures==0
                r=(f@M).reshape(1,-1)
                res=abs(r).max()
                if res<tol:break
                x=accelerate(x,r,np.ones((1,1)),hist)
            else:raise ArithmeticError((k,res,config))
            if k==16:x0=x.reshape(4,12,18,32)
            z=J(x,phase)[0]
            rows.append([k,z.real,z.imag,it,res,np.max(abs(f)),clock()-tic])
    finally:em._circuit=old;em.last=None
    return rows
def trial(job):
    idx,phase,eps,frac,extra=job
    file=dest/('_'.join(map(str,job))+'.csv')
    if file.exists():return file.name
    row=cases[idx];em,fn,b=setup_case(row)
    ks=widths if frac==1 and not extra else ([16,6,5,3] if not extra else [16,4,3])
    R=solveproject(row,em,fn,b,(phase,eps,frac,extra),ks)
    f=pd.DataFrame([[*job,*line] for line in R],columns='case phase eps amp3 amp4 K J imag it residual fullres cpu'.split())
    f.to_csv(file,index=False)
    return str(job)+' '+str(np.array(R)[:,1]-R[0][1])+' cost '+str(f.cpu.sum())
def tasks():
    z=[(0,p,e,1.,0.)for e in [.08,.04,.02,.12,.06]for p in (0,90,45)]
    z+=[(0,p,e,.5,0.)for e in [.02,.04]for p in (0,90)]
    z+=[(0,p,e,1.,1.)for e in [.02,.04,.08]for p in (0,)]
    return z
if __name__=='__main__':
    jobs=tasks()
    if len(sys.argv)==1:print(trial(jobs[0]))
    else:
        with mp.get_context('fork').Pool(int(sys.argv[1]),maxtasksperchild=2)as pool:
            for a in pool.imap_unordered(trial,jobs[int(sys.argv[2]):int(sys.argv[3])],chunksize=1):print(a,flush=True)
