"""New exploratory test after the main groups. Tune height *only* on inexpensive predictions."""
from robust49 import scan
from forecast49 import *
from scipy.optimize import brentq
import forecast49 as pr,fold49,upper49
media.append((1,.487,.010,.48,9600.,1))
k=12
# predefine shapes/status without looking at any converged curves
template=[((19,34,49),18,29,43,77,14,(14,149)),
          ((21,36,51),25,32,44,80,16,(141,24)),
          ((22,37,52),31,32,43,79,14,(32,59)),
          ((24,39,54),26,34,41,77,15,(10,143))]
levels=[6.92,6.965,6.993,7.04]
def shape(j,z):
    r,dx,_,ar,dr,zr,phi=template[j]
    return make(r,dx,z,ar,dr,zr,phi)
def getedge():
    return [shape(j,z) for j,z in enumerate(pd.read_csv('edge49/height.csv').z)]
def newsearch(h,d,n):
    return scan(newsearch.f,newsearch.l,newsearch.bq)
def pred(n=12):
    l,f=inputs(k);bq=estimate(f,l,'pair')
    w,z=scan(f,l,bq)
    sol=build(f,l,bq,'C47',w)
    out=[]
    for j,t in enumerate(levels):
        def score(height):
            return max(power(sol,d,w,7)[0] for d in shape(j,height))-t
        h=brentq(score,23.,54.,xtol=1.e-5)
        print(j,t,h,flush=True)
        out.append([j,t,h])
    pd.DataFrame(out,columns='j target z'.split()).to_csv('edge49/height.csv',index=False)
    pr.geo=getedge()
    # run actual predictor with recentered search and its own two observations
    src=inspect.getsource(pr.predict_band).replace("ax=build(f,l,bq,'ax49',.18)","").replace("W,_=search(ax,base,13)","W,_=scan(f,l,bq)")
    ns={};exec(src,dict(vars(pr),scan=scan),ns)
    ns['predict_band'](k,'edge49',n)
    m=np.load('edge49/band12.npz')
    r=[]
    for j,p in np.ndindex(4,2):
        d=pr.geo[j][p];v=power(sol,d,w,7)
        r.append([k,j,p,'pair','axis',w,v[0],v[1],v[2],*m['D'][j,p]])
    old=build(f,l,bq,'C47')
    for j,p in np.ndindex(4,2):
        d=pr.geo[j][p];v=power(old,d,.72,7)
        r.append([k,j,p,'pair','old',.72,v[0],v[1],v[2],*resampled(v[4],'X')])
    pd.DataFrame(r,columns='k j p mode method W I I0 update'.split()+upper49.dcols).to_csv('out49/curr12pair.csv',index=False)
    design.lock('edge49/before.sha256',['edge49.py','edge49/plan.md','edge49/height.csv','edge49/band12.npz','edge49/band12.csv','design49/rec12.npz','out49/curr12pair.csv'])
if __name__=='__main__':
    if 'design' in sys.argv:acquire(k);pred()
    if 'fold' in sys.argv:
        fold49.geo=getedge()
        fold49.main('near',list(product([12],range(4),range(2),['X'])),6)
    if 'upper' in sys.argv:
        upper49.geo=getedge()
        src=inspect.getsource(upper49.main).replace('ref49/Xfold','ref49/nearfold').replace('len(fold)==32','len(fold)==8').replace('ref49/high','edge49/high').replace('ref49/roots','edge49/roots').replace('ref49/trials','edge49/trials')
        ns={};exec(src,vars(upper49),ns);ns['main'](6)
