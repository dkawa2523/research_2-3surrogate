from spec49 import *
from score43 import project
from scipy.optimize import brentq
from pathlib import Path
def solve(k,j,p,I,g='X'):
    t=process_time();d=geo[j][p]
    try:
        x,z=exact(k,g,False)(d,I)
        W=z[6];diff=0.;n=1
    except (RuntimeError,ArithmeticError,ValueError,AssertionError):
        # Recover a fixed current by enforcing total absorbed power on the high side.
        f=exact(k,g);seen={}
        def eq(w):
            if w not in seen:seen[w]=f(d,w)
            return seen[w][1][-1]-I
        h=1.
        while eq(h)<0:h*=4
        W=brentq(eq,h/4,h,xtol=1.e-6)
        diff=eq(W);x,z=seen[W];n=1+len(seen)
    return [k,j,p,I,W,diff,n,process_time()-t,max(z[1:6]),*reduce(emop(g).mesh,x[2])],x
def one(job):
    k,j,p,I=job
    try:
        a,x=solve(k,j,p,I)
        if I in [7.,10.,17.]:
            np.save(f'ref49/field{k}_{j}_{p}_{int(I)}.npy',project(x[[0,2]],op('F').mesh).astype('f4'))
        return a,None
    except Exception as e:return None,(job,repr(e))
def bracket(job):
    k,j,s,D=job
    saved=[]
    def eq(t):
        if t not in D:
            a,_=solve(k,j,0,t);b,_=solve(k,j,1,t)
            y=200*(b[s+9]-a[s+9])/(a[-1]+b[-1])
            D[t]=y;saved.append([k,j,s,t,y,a[7]+b[7],max(a[8],b[8])])
        return D[t]
    ts=sorted(D);changes=[(a,b) for a,b in zip(ts,ts[1:]) if D[a]*D[b]<=0]
    a,b=changes[0];fl,fh=D[a],D[b]
    for it in range(28):
        if b-a<=.0021:break
        l,r=sorted(D,key=lambda i:abs(D[i]))[:2]
        t=l-D[l]*(l-r)/(D[l]-D[r])
        if not a<t<b or it>=9:t=(a+b)/2
        if min(t-a,b-t)<.0005:t=a+.002 if t-a<b-t else b-.002
        v=eq(t)
        if v*fl>0:a,fl=t,v
        else:b,fh=t,v
    assert b-a<=.0021 and fl*fh<=0
    return [k,j,s,a,b,fl,fh,len(changes),len(saved)],saved
dcols=[f'd{i}' for i in range(9)]
def tasks(df):
    for (k,j),q in df.groupby(['k','j']):
        if len(q)!=10:continue
        v=q.sort_values(['p','I'])[dcols].values.reshape(2,5,9)
        D=contrast(v);l=label(D)
        for s in np.flatnonzero(l):
            yield k,j,s,dict(zip([7.,8.5,10.,13.,17.],D[s]))
def main(n):
    fold=pd.read_csv('ref49/Xfold.csv');assert len(fold)==32
    with Pool(n) as pl:
        if 'scan' not in sys.argv:
            jobs=[(k,j,p,I) for (k,j),q in fold.groupby(['k','j']) if q.hi.max()<7 for p,I in product([0,1],[7.,8.5,10.,13.,17.])]
            print('jobs',len(jobs),flush=True)
            out=[]
            for a,err in pl.imap_unordered(one,jobs):
                if err:print('failure',err,flush=True);continue
                out.append(a)
                if len(out)%10==0:print(len(out),flush=True)
                pd.DataFrame(out,columns='k j p I W delta calls cpu res'.split()+dcols).sort_values(['k','j','p','I']).to_csv('ref49/high.csv',index=False)
        jobs=list(tasks(pd.read_csv('ref49/high.csv')));print('roots',len(jobs),flush=True)
        out=[];samples=[]
        for a,b in pl.imap_unordered(bracket,jobs):
            out.append(a);samples.extend(b)
            pd.DataFrame(out,columns='k j s lo hi fl fh changes calls'.split()).sort_values(['k','j','s']).to_csv('ref49/roots.csv',index=False)
            pd.DataFrame(samples,columns='k j s I d cpu res'.split()).to_csv('ref49/trials.csv',index=False)
            print('root',len(out),len(samples),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
