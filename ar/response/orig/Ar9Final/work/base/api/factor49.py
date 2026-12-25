"""Exploratory grid contrast at X roots and direct Y brackets. Never used by the predictor."""
from upper49 import *
import model49,edge49
from fastem38 import FastEM
grid={'X':(22,15,40,7,6),'Y':(26,18,48,8,7),'XB':(22,15,40,8,7),'YA':(26,18,48,7,6),
      'radial':(26,15,40,7,6),'depth':(22,18,40,7,6),'theta':(22,15,48,7,6),
      'Bessel':(22,15,40,8,6),'Fourier':(22,15,40,7,7)}
@lru_cache(None)
def custom(g):
    a,b,c,h,v=grid[g]
    return FastEM(Mesh(a,b,c),h,v)
def work(job):
    k,j,s,p,I,g=job
    model49.emop=custom
    d=(edge49.getedge() if k==12 else geo)[j][p]
    fn=exact(k,g,False)
    run=fn.__closure__[list(fn.__code__.co_freevars).index('fn')].cell_contents
    for alpha in ([.3,.5,.79,.9] if (k,j,p)==(11,2,0) else [.79,.5,.3,.9]):
        try:
            x,z=run((media[k][0],media[k][1]),d,I,g,relax=alpha,tol=3.e-9)
            y=reduce(custom(g).mesh,x[2])
            return [k,j,s,p,I,g,z[6],max(z[1:6]),y[s],y[-1],alpha]
        except Exception as e:print(job,alpha,str(e)[:65],flush=True)
    raise ValueError(job)
def collect():
    jobs=[]
    for k,j,s,I in [(10,1,2,11.1923),(11,2,6,11.7766)]:
        for g in grid:jobs.append((k,j,s,I,g))
    for k,j,s,lo,hi in [(10,1,2,11.232,11.240),(11,2,6,12.37,12.50),(12,0,0,11.45,11.49),(11,3,3,10.723348619884586,10.724348619884586),(10,1,4,12.871302482402908,12.872302482402908)]:
        for I in (lo,hi):jobs.append((k,j,s,I,'Y'))
    trials=[(k,j,s,p,I,g) for k,j,s,I,g in jobs for p in [0,1]]
    rows=[]
    with Pool(6) as pl:
        for a in pl.imap_unordered(work,trials):
            rows.append(a);print(len(rows),a,flush=True)
            pd.DataFrame(rows,columns='k j s p I g W res Ps L alpha'.split()).sort_values(['k','j','s','g','I','p']).to_csv('ref49/factor.csv',index=False)
def report():
    a=pd.read_csv('ref49/factor.csv')
    rows=[]
    for key,v in a.groupby(['k','j','s','g','I']):
        assert len(v)==2
        b=v.sort_values('p').Ps.values
        rows.append([*key,100*(b[1]-b[0])/v.L.mean(),v.res.max()])
    t=pd.DataFrame(rows,columns='k j s g I d res'.split())
    t.to_csv('audit49/factor.csv',index=False);print(t.to_string(index=False))
if __name__=='__main__':
    if 'run' in sys.argv:collect()
    report()
