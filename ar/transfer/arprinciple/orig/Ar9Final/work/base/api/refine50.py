"""Iterative reference sign bracketing independent of predictions."""
from direct50 import *
from scipy.optimize import brentq
import inspect,time,traceback
angles=[7.,8.5,10.,13.,17.]
ds=[f'd{i}' for i in range(9)]
def array(d):
    return d.sort_values(['p','I'])[ds].values.reshape(2,5,9)
def tasks(a):
    items=[]
    for (k,j,m),d in a.groupby(['k','j','m']):
        if len(d)!=10 or (d.it<0).any():continue
        y=ct(array(d))
        for s,sign in enumerate(lab(y[0],y[-1])):
            if not sign:continue
            r=np.where(y[1:,s]*y[:-1,s]<0)[0]
            if len(r)==1:items.append((int(k),int(j),int(m),s,int(r[0]),y[:,s].tolist()))
    return items
src=inspect.getsource(physics.compute)
src=src.replace('    for it in range(110):','    if seed is not None:n,T,h,r=seed\n    for it in range(110):')
src=src.replace('return np.stack((n,T,P,h+r)),','return (n,T,h,r),P,')
assert src.count('if seed')==1 and 'return (n,T,h,r),P,' in src
def refine(arg):
    k,j,m,s,idx,values=arg
    setup(k)
    em=op50(m);model49.emop=lambda g:em
    f=model49.exact(k,'direct',False)
    run=f.__closure__[list(f.__code__.co_freevars).index('fn')].cell_contents
    ns=dict(run.__globals__);exec(src,ns)
    seeds=[[],[]]; rows=[]
    def point(I):
        v=[]
        for p in range(2):
            t=process_time()
            hist=sorted(seeds[p],key=lambda v:abs(v[0]-I))
            ns['seed']=None
            if hist:
                i,x=hist[0];ns['seed']=x
                if len(hist)>1:
                    ii,y=hist[1];c=(I-i)/(ii-i)
                    if abs(c)<3:ns['seed']=x+c*(y-x)
            for alpha in ([.79,.5,.32] if hist or k not in (15,23) else [.5,.79,.32]):
                try:
                    rec,P,z=ns['compute'](media[k][:2],devices[j][p],I,'direct',relax=alpha,tol=2.e-9)
                    break
                except Exception as ex:ns['seed']=None;err=str(ex)
            else:raise ValueError((arg,I,err))
            seeds[p].append((I,np.stack(rec)))
            d=reduce(em.mesh,P)
            rows.append([k,j,m,I,p,alpha,z[0],max(z[1:6]),z[6],process_time()-t,*d,s])
            v.append(d)
        return ct(np.array(v))[s]
    a=np.array(angles);b=np.array(values)
    left,right=a[idx:idx+2]
    slope0=np.sign(b[idx]);prefix=[k,j,m,s]
    for r in range(10):
        if right-left<.00051:break
        ids=np.argsort(abs(a-(left if abs(b[a==left][0])<abs(b[a==right][0]) else right)))[:5]
        def fn(x):return np.polynomial.polynomial.polyval(np.log(x/10),coef)
        coef=np.polynomial.polynomial.polyfit(np.log(a[ids]/10),b[ids],len(ids)-1)
        try:guess=brentq(fn,left,right)
        except ValueError:guess=(left+right)/2
        if guess-left<.00024:guess=left+.00038
        if right-guess<.00024:guess=right-.00038
        if right-left<.00097:guess=(left+right)/2
        f=point(guess)
        a=np.r_[a,guess];b=np.r_[b,f]
        if f*slope0>0:left=guess
        else:right=guess
    assert 0<right-left<.00051
    file=Path('ref/root_%d_%d_%d_%d.csv'%tuple(prefix))
    tmp=file.with_suffix('.new');pd.DataFrame(rows,columns=columns+['s']).to_csv(tmp,index=False);tmp.replace(file)
    return [*prefix,left,right,len(rows),sum(x[9] for x in rows)]
def start():
    while True:
        a=pd.read_csv('ref/nodes.csv')
        jobs=[j for j in tasks(a) if not Path('ref/root_%d_%d_%d_%d.csv'%j[:4]).exists()]
        if not jobs:
            if len(a)>=620:break
            time.sleep(6);continue
        n=7 if len(a)>=620 else 3
        print('batch',len(a),len(jobs),n,flush=True)
        with Pool(n) as pl:
            for item in pl.imap_unordered(refine,jobs[:n*3] if n==3 else jobs):
                print('root',item,flush=True)
if __name__=='__main__':start()
