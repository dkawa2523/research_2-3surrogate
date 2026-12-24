"""Post-hoc rerun: isolate numerical failure from beta uncertainty by using two linearization centers.
No change to the 3D iteration count, no additional observations."""
from run49 import *
def scan(f,l,bq):
    a0=build(f,l,bq,'ax49',.18);a1=build(f,l,bq,'ax49',.72)
    vals=[];states=[]
    for w in nodes:
        i,i0,r,y,P=adaptive(a1 if w>=.36 else a0,base,w,13)
        vals.append([i,i0,r]);states.append((y,P))
    v=np.array(vals);w=pick(v[:,0])
    return w,v
def candidate(k,bq,f,l,mode):
    t=process_time();w,v=scan(f,l,bq)
    a=build(f,l,bq,'C47',w)
    out=[]
    for j,p in np.ndindex(4,2):
        d=geo[j][p]
        i,i0,r,x,P=power(a,d,w,7)
        out.append([k,j,p,mode,bq[0],bq[1].min(),w,i,r,v[:,2].max()])
    print(k,mode,'W',round(w,5),'update',v[:,2].max(),'CPU',process_time()-t,flush=True)
    return out,[[k,mode,v0,*u] for v0,u in zip(nodes,v)]
def run(k):
    l,f=inputs(k);lo,hi=allowed(l,f['a'])
    sols=[('pair',estimate(f,l,'pair')),('mid',estimate(f,l,'mid'))]
    for name,v in zip(['left','right'],[lo+.001*(hi-lo),hi-.001*(hi-lo)]):
        sols.append((name,(v,[A,B][l].qof(f['a'],v))))
    out=[];sc=[]
    for n,bq in sols:
        rows,raw=candidate(k,bq,f,l,n)
        out.extend(rows);sc.extend(raw)
    pd.DataFrame(out,columns='k j p mode beta qmin W I update ax_max'.split()).to_csv(f'audit49/recenter{k}.csv',index=False)
    pd.DataFrame(sc,columns='k mode W I I0 update'.split()).to_csv(f'audit49/curves{k}.csv',index=False)
def score():
    x=pd.concat([pd.read_csv(f'audit49/recenter{k}.csv') for k in tests])
    d=x.merge(pd.read_csv('ref49/Xfold.csv'),on=['k','j','p'],suffixes=('','ref'))
    d['e']=abs(d.I-d.Iref)*1000
    d['ub']=np.maximum(abs(d.I-d.lo),abs(d.I-d.hi))*1000
    print(d.groupby(['k','mode']).agg({'W':'first','ax_max':'max','e':['mean','max'],'ub':'max'}).round(6))
    print(d.groupby('mode').e.agg(['mean','max']))
    y=d.query("mode!='pair'").groupby(['k','j','p']).I.agg(['min','max'])
    print('inferred model span',((y['max']-y['min'])*1000).groupby('k').agg(['mean','max']))
    d.to_csv('audit49/recenter.csv',index=False)
if __name__=='__main__':
    if 'run' in sys.argv:
        with Pool(2) as pl:pl.map(run,tests)
    score()
