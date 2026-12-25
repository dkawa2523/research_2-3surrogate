from predict49 import *
from propose48 import resampled,project,amp
from scipy.interpolate import interp1d
from types import FunctionType
nodes=.72*2.**np.arange(-4,2)
def pick(v):
    i=np.clip(np.argmin(v),1,len(v)-2)
    a,b,c=v[i-1:i+2];z=a-2*b+c
    return nodes[i]*2**np.clip(.5*(a-c)/z,-1,1) if z>0 else nodes[np.argmin(v)]
def estimate(f,l,mode):
    b,q,c=infer2(f,l,mode)
    return b,q
def scale(a,W):
    z=a.copy();z[[0,2,3]]*=W/.72
    return z
def build(f,l,BQ,g,W=.72):
    a=dict(f,a=scale(f['a'],W))
    fn=FunctionType(low.__code__,dict(vars(core48),infer2=lambda *args:(*BQ,0.)),'build',low.__defaults__)
    return fn(a,l,g)[0]
def search(h,d,n):
    y=np.array([adaptive(h,d,w,n)[:3] for w in nodes])
    return pick(y[:,0]),y
def predict(k,mode='pair',additional=True):
    l,f=inputs(k);t=process_time()
    ca=f['ca'].item()+(f['ch'].item() if mode=='pair' else 0.)
    bq=estimate(f,l,mode)
    ax=build(f,l,bq,'ax49',.18)
    w,z=search(ax,base,13)
    t1=process_time()
    u=build(f,l,bq,'C47',w)
    t2=process_time();rows=[];samples=[];fields=[]
    def evaluate(h,d,W,n,method,s):
        t=process_time()
        i,i0,r,x,P=s(h,d,W,n)
        y=resampled(P,'X')
        dt=process_time()-t
        rows.append([k,j,p,mode,method,W,i,i0,r,dt,*y])
        if method=='axis':fields.append(np.stack([x[0],P]))
    for j,p in np.ndindex(4,2):evaluate(u,geo[j][p],w,7,'axis',power)
    budget=process_time()-t+ca
    print(k,mode,'axis',w,budget,'I',np.round(np.array([r[6] for r in rows]),4),'max update',max(r[8] for r in rows),flush=True)
    np.savez(f'out49/axis{k}{mode}.npz',w=w,scan=z,beta=bq[0],q=bq[1],fields=np.stack(fields),times=[ca,t1-t,t2-t1,budget])
    if additional:
        old=build(f,l,bq,'C47')
        coarse=build(f,l,bq,'tiny49',.18)
        for j,p in np.ndindex(4,2):
            d=geo[j][p];evaluate(old,d,.72,7,'old',power)
            c,y=search(coarse,d,10)
            samples.append(y)
            evaluate(u,d,c,7,'shape',adaptive)
            evaluate(old,d,w,7,'unscaled',adaptive)
            evaluate(u,d,w,14,'long',power)
        np.save(f'out49/scan{k}.npy',np.array(samples))
    pd.DataFrame(rows,columns='k j p mode method W I I0 update cpu'.split()+[f'd{i}' for i in range(9)]).to_csv(f'out49/curr{k}{mode}.csv',index=False)
def both(k):
    predict(k);predict(k,'mid',False)
if __name__=='__main__':
    with Pool(4) as pool:pool.map(both,tests)
