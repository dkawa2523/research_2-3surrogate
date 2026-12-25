from turn45 import *
from subbudget.run import Lift,remap,G
import design
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys,time
J=[0,1,2,4]
old=[devices[j] for j in ids]
geos=[
 ((25,40,55),18,30,42,79,15,(11,154)),
 ((25,40,55),18,30,42,79,15,(13,156)),
 ((25,40,55),18,30,42,79,15,(24,167)),
 ((28,41,54),23,32,39,83,14,(18,142)),
 ((32,47,62,77),28,29,41,77,14,(22,165)),
 ((52,69,86,103),35,33,41,84,15,(5,146)),
 ((27,43,59),21,32,45,77,17,(6,99)),
 ((38,57,76),33,28,37,74,13,(65,158))]
new=[make(*s) for s in geos]
def tracer(grid,steps):
    ma=Mesh(*G[grid][:2],1)
    a=compute(centre,base,7.5,'ax')[0]
    x=remap(a,ma)
    return [Lift(scale_rec(x,r/7.5),centre,steps,grid,ma) for r in (4.6,13.,7.5)]
def predict(job):
    dataset,method,grid,steps,med=job
    group=old if dataset=='pilot' else new
    v=[];e=[];n=[];times=[]
    costs=[]
    for p in range(0,len(group),4):
        t=process_time()
        if method=='proxy':
            s=tracer(grid,steps);acq=0
        else:
            import subbudget.run as bg
            s,_,acq,_=bg.setup(med//2,med%2,method,grid,steps)
        te=process_time()
        for g in group[p:p+4]:
            for dev in g:
                for j in J:
                    b=s[{0:0,1:2,2:2,4:1}[j]]
                    P,N=b.run(dev,curr[j]);m=b.op.m
                    v.append(reduce(m,P))
                    e.append([b.trace[-1],(P*m.v).sum(),N.max()])
                    if method!='proxy':n.append(np.stack([N,P]).astype('f4'))
        times.append([acq,te-t,process_time()-te])
    V=np.full((len(group),2,5,9),np.nan);V[:,:,J]=np.stack(v).reshape(len(group),2,4,9)
    t=process_time();r=roots(V,J);diag=process_time()-t
    np.savez(f'{dataset}/{method}{med}{grid}{steps}.npz',R=r,V=V,E=e,times=times,decision=diag,fields=np.array(n))
    print(job,np.round(np.sum(times,axis=1)+diag,2),'res',np.max(np.array(e)[:,0]),'strong',np.sum(abs(label(contrast(V)))),flush=True)
def checkpilot(m):
    d=pd.read_csv('prior/turn/mix.csv')
    v=np.array([np.load(f'pilot/proxy0{g}{m}.npz')['R'] for g in 'FX'])
    d['coarse']=v[0,d.j,d.s];d['fine']=v[1,d.j,d.s]
    d['raw']=d.X-d.F;d['diff']=d.fine-d.coarse
    d['err']=d['raw']-d['diff'];print(d.groupby('l').size())
    print(d[['raw','diff','err']].describe())
    print('corr',d['raw'].corr(d['diff']),'MAE',d.err.abs().mean())
    print(d.query("l==0 and i==0")[['j','s','F','coarse','raw','diff','err']].round(4).to_string(index=False))
    d.to_csv(f'pilot/diag{m}.csv',index=False)
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        with Pool(2,maxtasksperchild=1) as pl:pl.map(predict,[('pilot','proxy',g,12,0) for g in 'FX'])
        checkpilot(12)
    if sys.argv[1]=='new':
        with Pool(3,maxtasksperchild=1) as pl:
            pl.map(predict,[('forecast','proxy',g,12,0) for g in 'FX']+[('forecast','near','F',12,k) for k in range(4)],chunksize=1)
