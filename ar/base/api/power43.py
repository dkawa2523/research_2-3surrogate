"""Prospective 3-point screen of the drive curve. The approximate plasma is meridional.
The RF field includes all retained azimuthal modes in both prediction and reference."""
from branch import *
from types import SimpleNamespace,FunctionType
import sys
configs=[(25,40,55),(27,42,57),(26,42,58),(28,44,60),(24,39,54),(27,41,55),(25,42,59),(29,43,57)]
sets=[make(r,x,z,ar,dr,zr,(a,b)) for r,(x,z,ar,dr,zr,a,b) in zip(configs,[
(14,30,41,80,15,26,155),(17,30,43,81,16,21,163),(15,31,40,84,14,19,150),(18,32,42,79,15,23,161),
(16,29,40,83,14,24,155),(13,29,42,81,16,28,147),(19,32,44,86,16,30,166),(16,31,44,79,16,26,156)])]
watts=[.001,.8,6.]
class MeanRF:
    def __init__(self):
        self.mesh=op('ax').mesh
        self.full=op('F')
    def field(self,n,T,gas,d,I):
        m=self.full.mesh
        self.full.last=None
        p,_,_,r,s,w=self.full.field(np.broadcast_to(n,m.shape),np.broadcast_to(T,m.shape),gas,d,I)
        return p.mean(-1,keepdims=True),None,None,r,s,w
@lru_cache(None)
def proj(g):return MeanRF()
mean_compute=FunctionType(space['compute'].__code__,dict(vars(physics),op=proj),'mean',space['compute'].__defaults__)
def truth(i,g):return newlaw(g) if i else [.49,1.88,56.,.245,.803]
def makepred(job):
    i,j,k=job
    t=np.load(f'power/estimate{i}.npy')
    result=[]
    for w in watts:
        t0=process_time();y,b=mean_compute(t,sets[j][k],6.,'ax',target=w)
        result.append([i,j,k,w,b[-1],process_time()-t0,max(b[1:6])])
    return result
def makefull(job):
    g,i,j,k,w=job
    t0=process_time()
    y,b=space['compute'](truth(i,g),sets[j][k],6.,g,target=w)
    return [i,j,k,w,b[-1],process_time()-t0,max(b[1:6])]
cols=['i','j','k','W','I','cpu','res']
if __name__=='__main__':
    if 'prior' in sys.argv:
        for i in range(2):
            t0=process_time()
            r=compute(truth(i,'ax'),*shots[2])[0]
            t=infer(r[None]);np.save(f'power/estimate{i}.npy',t)
            print(i,t,process_time()-t0,flush=True)
        with Pool(5) as pl:ls=sum(pl.map(makepred,product(range(2),range(8),range(2))),[])
        pd.DataFrame(ls,columns=cols).to_csv('power/before.csv',index=False)
    if 'full' in sys.argv:
        for g in 'FX':
            with Pool(7) as pl:ls=pl.map(makefull,product([g],range(2),range(8),range(2),watts),chunksize=1)
            pd.DataFrame(ls,columns=cols).to_csv(f'power/{g}.csv',index=False);print(g,flush=True)
    if 'score' in sys.argv:
        dat=[pd.read_csv('power/'+g+'.csv') for g in ['before','F','X']]
        a,b,c=[x.I.values.reshape(2,-1,3) for x in dat]
        def event(z):return (z[...,0]>6)&(z[...,1]<6)&(z[...,2]>6)
        p,f,x=map(event,[a,b,c]);st=f==x
        rows=[]
        for i in range(2):
            err=abs(a[i]-c[i])
            rows.append([i,st[i].sum(),sum(st[i]&x[i]),sum(st[i]&x[i]&p[i]),sum(st[i]&~x[i]&p[i]),sum(st[i]&x[i]&~p[i]),err.mean(),*err.mean(0),*[df[df.i==i].cpu.sum() for df in dat]])
        table=pd.DataFrame(rows,columns='medium stable both tp fp fn MAE low middle high cpu_pred cpu_F cpu_X'.split())
        table.to_csv('power/results.csv',index=False);print(table.to_string(index=False))
