"""Independent W scans, followed by secant intervals. Prediction point only used for cost separation."""
from spec49 import *
def ref(job):
    k,j,p,g=job;d=geo[j][p]
    z=pd.read_csv(f'out49/curr{k}pair.csv').query('j==@j and p==@p').set_index('method')
    W=z.loc['axis','W']; src={};sol=exact(k,g)
    def at(w):
        w=round(w,10)
        if w not in src:
            t=process_time();x,a=sol(d,w)
            src[w]=[a[-1],max(a[1:6]),a[0],process_time()-t,*reduce(emop(g).mesh,x[2])]
        return src[w][0]
    def f(x):return at(np.exp(x))
    try:
        grid=np.log([.0225,.09,.36,.72,1.44])
        sample=np.array([f(x) for x in grid])
        j0=sample.argmin()
        assert 0<j0<len(grid)-1 and np.all(np.diff(sample[:j0+1])<0) and np.all(np.diff(sample[j0:])>0)
        def poly(x,y):
            a,b,c=np.polyfit(x-x[1],y,2)
            assert a>0
            return x[1]-.5*b/a,c-b*b/(4*a)
        x0,_=poly(grid[j0-1:j0+2],sample[j0-1:j0+2])
        for h in (.17,.031,.008):
            xs=x0+np.array([-h,0,h]);v=np.array([f(t) for t in xs])
            x0,ii=poly(xs,v)
            if v[1]<=min(v[0],v[2]) and h<=.031:break
        assert v[1]<=min(v[0],v[2])
        a=np.array(sorted(src));y=np.array([src[w][0] for w in a]);i=y.argmin()
        l,r=np.diff(np.log(a[i-1:i+2]))
        lo=y[i]-max((y[i-1]-y[i])*r/l,(y[i+1]-y[i])*l/r)
        ss=np.diff(y)/np.diff(np.log(a))
        row=[*job,lo,y[i],np.exp(x0),ii,at(W),at(.72),np.diff(ss).min(),len(src)]
        return row,[[*job,w,*b] for w,b in src.items()],None
    except Exception as e:
        return None,[[*job,w,*b] for w,b in src.items()],[*job,repr(e)]
def main(tag,jobs,n):
    out=[];samples=[];errs=[]
    with Pool(n) as pl:
        for a,b,err in pl.imap_unordered(ref,jobs):
            if a:out.append(a)
            if err:errs.append(err)
            samples.extend(b)
            pd.DataFrame(out,columns='k j p g lo hi W I at_new at_old convex calls'.split()).sort_values(['k','j','p']).to_csv('ref49/'+tag+'fold.csv',index=False)
            pd.DataFrame(samples,columns='k j p g W I residual it cpu'.split()+[f'd{i}' for i in range(9)]).sort_values(['k','j','p','W']).to_csv('ref49/'+tag+'raw.csv',index=False)
            print(len(out),err if err else a[:4],len(samples),flush=True)
    if errs:print(errs)
if __name__=='__main__':
    g=sys.argv[1]
    jobs=list(product(tests,range(4),range(2),[g]))
    if g=='Y':jobs=[a for a in jobs if a[1] in [0,2] and a[2]==0]
    main(g,jobs,int(sys.argv[2]))
