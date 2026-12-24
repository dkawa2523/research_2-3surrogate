"""A fresh event-only challenge to a 1 pp buffer proposed after initial results."""
from holdout43 import *
from multiprocessing import Pool
def geometry():
    rng=np.random.default_rng(431111)
    result=[];params=[]
    for j in range(16):
        n=int(rng.integers(3,5))
        step=int(rng.integers(15,22))
        a=int(rng.integers(24,62))
        radii=tuple(a+step*k for k in range(n))
        dx=int(rng.integers(15,min(46,148-radii[-1])))
        zr=int(rng.integers(11,19));zc=int(rng.integers(zr+9,zr+20))
        ar=int(rng.integers(33,51));dr=int(rng.integers(63,93))
        aa=int(rng.integers(2,36));ab=int(rng.integers(95,177))
        result.append((np.mean(radii)>75,make(radii,dx,zc,ar,dr,zr,(aa,ab))))
        params.append([j,radii,dx,zc,ar,dr,zr,aa,ab])
    return result,params
items,config=geometry()
def newlaw(g):
    m=op(g).mesh
    x=(m.r[None,:,None]/R)**2+(2*m.z[:,None,None]/H-1)**2
    return [.55,1.77,53.+20.*(x-(x*m.v).sum()/m.vol),.26,.82]
def predict():
    tic=process_time()
    X=np.stack([compute(newlaw('ax'),*s)[0] for s in shots[:3]])
    th=infer(X)
    probes=[Probe(x,th) for x in [X[0],X[1],np.sqrt(X[0]*X[1])]]
    vals=[]
    for large,row in items:
        for d in row:
            for I in currents:
                b=probes[anchor(4 if large else 0,I)]
                vals.append(b.predict(d,I))
    V=np.array(vals).transpose(1,0,2).reshape(3,-1,2,3,9)
    D=contrast(V)
    t1=process_time()-tic
    np.savez('margin/prior.npz',X=X,t=th,V=V,D=D,cpu=t1)
    sch=perform(X,items,'scale')
    np.savez('margin/scale.npz',**sch)
    pd.DataFrame(config,columns='j radii dx zc ar dr zr first last'.split()).to_csv('margin/geom.csv',index=False)
    print(th,t1,sum(sch['cost']),max(sch['rms']),flush=True)
def task(job):
    g,j,k,I=job
    y,b=compute(newlaw(g),items[j][1][k],I,g)
    return reduce(op(g).mesh,y[2]),b
def reference_test():
    with Pool(5) as pool:
        for g in 'FX':
            out=pool.map(task,list(product([g],range(len(items)),range(2),currents)),chunksize=1)
            V=np.stack([z[0] for z in out]).reshape(len(items),2,3,9)
            np.savez('margin/ref'+g+'.npz',V=V,D=contrast(V),diag=[z[1] for z in out]);print(g,flush=True)
def summarize():
    F,X=[np.load('margin/ref'+g+'.npz')['D'] for g in 'FX']
    pred=np.load('margin/prior.npz')['D']
    q=pred[1]
    a,b=q[...,0],q[...,2]
    M=np.abs(np.maximum(np.minimum(a,-b),np.minimum(-a,b))-2.)
    E=label(X);stable=E==label(F)
    r=[]
    for name,D,flag in [('mean',pred[0],M>=0),('first',q,M>=0),('second',pred[2],M>=0),('keep',q,M>1),('scale',np.load('margin/scale.npz')['D'],M>=0)]:
        keep=stable&flag;out=label(D)
        r.append([name,stable.sum(),(stable&(E!=0)).sum(),flag.sum(),keep.sum(),(keep&(E!=out)).sum(),(keep&(E==out)&(E!=0)).sum(),(keep&(E==0)&(out!=0)).sum(),(keep&(E!=0)&(out==0)).sum(),np.mean(abs(D-X))])
    df=pd.DataFrame(r,columns='method stable positives accepted count errors tp fp fn d_mae_all'.split())
    print(df.to_string(index=False));df.to_csv('margin/out.csv',index=False)
    pd.DataFrame([ [j,s,M[j,s],stable[j,s],E[j,s],label(q)[j,s],*X[j,s],*q[j,s]] for j,s in np.ndindex(E.shape)],columns='j s margin stable true guess d6 d10 d17 p6 p10 p17'.split()).to_csv('margin/locations.csv',index=False)
if __name__=='__main__':
    if 'prior' in sys.argv:predict()
    if 'ref' in sys.argv:reference_test()
    if 'score' in sys.argv:summarize()
