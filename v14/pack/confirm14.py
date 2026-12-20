"""Final independent numerical test. New geometry, load, seeds and interface alignment."""
from finish14 import *
import integrated14
cfg=(28,24,2.54,1.32)
tasks=['FE1','FE4','exact','hidden']
bl=[4,20,44]
def keysfinal():return [('layer',f,18200+100*j+i) for j,f in enumerate(['irreg','unseen']) for i in range(10)]
def model(key,hidden):
    m,a=mat14(*key)
    if not hidden:return m,a
    # 94 half-intervals with nine materials, many interfaces not at output planes
    R=np.repeat((m[:-1]-m[1:])*.5,2);a=np.repeat(.5*a,2)
    jumps=np.where((np.diff(R)!=0)|(np.diff(a)!=0))[0]+1
    for j in jumps:
        R[j]=R[j-1];a[j]=a[j-1]
    return np.cumsum(np.r_[R,m[-1]][::-1])[::-1],a
def source(key,t):
    mat=model(key,t=='hidden')
    if t=='hidden':return solve2(mat,72,'fe',2)[::2].copy()
    if t=='exact':return solve2(mat,72,'exact')
    return solve2(mat,72,'fe',int(t[-1]))
def prep():
    rows=[];blobs=[]
    for key in keysfinal():
        for t in tasks:
            Y=source(key,t)
            for k in labels:
                buf=code(Y,k)
                rows.append([len(blobs),*key,t,k,(estimate(Y)[1]<0).sum()])
                blobs.append(buf)
    pd.DataFrame(rows,columns='slot section family seed task method negatives'.split()).to_csv('data/final_index.csv',index=False)
    Path('data/final.bin').write_bytes(b''.join(blobs))
    with open('data/final.sha','w') as f:
        for name in ['confirm14.py','finish14.py','integrated14.py','data/final.bin','data/final_index.csv','final_plan.txt']:
            print(hashlib.sha256(Path(name).read_bytes()).hexdigest(),name,file=f)
    print('locked',len(blobs))
def source_fields():
    n,m,w,h=cfg
    x=(np.arange(n)[:,None]+.5)/n;y=(np.arange(m)+.5)/m
    return [.01+np.exp(-79*(x-.71)**2-25*(y-.41)**2),.03+1.*((abs(x-.32)<.14)&(abs(y-.63)<.19))+.52*((abs(x-.78)<.095)&(abs(y-.16)<.12))]
def direct_integrated(mat,bs):
    # exact vertical dynamic stiffness. factor all sheets once per spectral value.
    m,a=mat;R=m[:-1]-m[1:]
    res=np.zeros((len(bs),len(m),cfg[0]*cfg[1]));out={}
    for cap,L,H in integrals():
        x=np.sqrt(R[:,None]*a[:,None]*L);x[x==0]=1.e-15
        u=x/R[:,None]
        D0=u/np.tanh(x);sub=-u/np.sinh(x)
        F=np.zeros((len(m),len(L)))
        F[:-1]=D0;F[1:]+=D0;F[-1]+=1/m[-1]
        r=np.empty_like(sub)
        for i in range(len(m)-1):
            r[i]=sub[i]/F[i];F[i+1]-=sub[i]*r[i]
        for j,b in enumerate(bs):
            g=np.zeros_like(F);g[b]=1.
            for i in range(b,len(m)-1):g[i+1]=-g[i]*r[i]
            g/=F
            for i in range(len(m)-2,-1,-1):g[i]-=g[i+1]*r[i]
            res[j]+=(H@g.T).T
        out[cap]=res.copy()
    return out
def work(item):
    key,df=item
    f=[dctn(a,norm='ortho').ravel() for a in source_fields()]
    W=weights(cfg,None)
    out=[]
    for missing in [False,True]:
        mat=model(key,missing);s=1+int(missing)
        G=direct_integrated(mat,[b*s for b in bl])
        for row in df[(df.task=='hidden')==missing].itertuples():
            for name in ([row.method,'analytic'] if row.method=='unpooled' else [row.method]):
                for j,b in enumerate(bl):
                    U,w=analytic(row.blob,b) if name=='analytic' else dec14(row.blob,b,name)
                    p=U@(w@W)
                    z=G[caps[-1]][j,::s];h=G[caps[-2]][j,::s]
                    for ix,q in enumerate(f):
                        out.append([row.seed,row.family,row.task,name,b,ix,norm((p-z)*q)/norm(z*q),norm((z-h)*q)/norm(z*q)])
    return out
def score():
    verifyhold()
    for line in Path('data/final.sha').read_text().splitlines():
        sha,name=line.split();assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
    integrated14.size2=cfg
    integrals.cache_clear();integrals()
    d=pd.read_csv('data/final_index.csv')
    raw=Path('data/final.bin').read_bytes()
    d['blob']=[raw[i*256:i*256+256] for i in d.slot]
    jobs=[(key,d[d.seed==key[-1]]) for key in keysfinal()]
    with Pool(4) as pool:
        v=[]
        for i,r in enumerate(pool.imap(work,jobs)):v+=r;print(i,flush=True)
    d=pd.DataFrame(v,columns='seed family task method b type error limit'.split())
    d.to_csv('data/final.csv',index=False)
    print(d.groupby(['task','method']).error.median().unstack().mul(100).round(6).to_string())
    print(d.groupby('task').limit.median()*100)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='prep':prep()
    else:score()
