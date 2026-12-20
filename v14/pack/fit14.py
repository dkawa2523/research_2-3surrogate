"""Single nonnegative least squares in temperature units, instead of clipping local inversions."""
from confirm14 import *
from scipy.optimize import nnls
def pack47(m,x):
    lim=max(1.e-16,x.max())
    a=np.rint(m*(16777215/m[0])).astype('<u4').view('u1').reshape(-1,4)[:,:3]
    return np.array([m[0],lim],'<f8').tobytes()+a.tobytes()+np.rint(x*(65535/lim)).astype('<u2').tobytes()+b'\0\0'
def tempfit(Y,local=False):
    V,q,L=basis(Y.shape[1],1)
    t=(Y@V).T
    m,u=t[0]/q[0],t[1]/q[1]
    lo=(2*u[:-1]+u[1:])/6
    hi=(u[:-1]+2*u[1:])/6
    if local:
        v=(u[:-1]-u[1:])/(m[:-1]-m[1:])
        h=np.r_[1-v[0],v[:-1]-v[1:],v[-1]-u[-1]/m[-1]]/L[0]
        A=np.zeros((48,47));np.fill_diagonal(A,lo);np.fill_diagonal(A[1:],hi)
    else:
        G=m[ind]
        A=G[:,:-1]*lo+G[:,1:]*hi;h=(m-u)/L[0]
    x=nnls(A,h,maxiter=1200)[0]
    return pack47(m,x)
def cases(key,t):
    Y=source(key,t)
    return [whole(Y),tempfit(Y,True),tempfit(Y),code(Y,'native1')]
def evaluatefit(args):
    key,blobs=args
    W=weights(cfg,None)
    fs=[dctn(f,norm='ortho').ravel() for f in source_fields()]
    out=[]
    for ishidden in [0,1]:
        if not any((t=='hidden')==ishidden for t in blobs):continue
        mat=model(key,ishidden);s=ishidden+1
        G=direct_integrated(mat,[b*s for b in bl])
        for t,batch in blobs.items():
            if (t=='hidden')!=ishidden:continue
            for k,buf in zip(['clip','localNN','integralNN','native1'],batch):
                for j,b in enumerate(bl):
                    U,w=analytic(buf,b) if k!='native1' else dec14(buf,b,k)
                    p=U@(w@W)
                    z=G[caps[-1]][j,::s]
                    for i,f in enumerate(fs):
                        out.append([key[1],key[2],t,k,b,i,norm((p-z)*f)/norm(z*f)])
    return out
def keysother():
    return [('layer',f,19200+100*j+i) for j,f in enumerate(['irreg','unseen']) for i in range(10)]
def prepare():
    blobs=[]
    for key in keysother():
        for t in ['FE1','hidden']:blobs+=cases(key,t)
    Path('data/robust.bin').write_bytes(b''.join(blobs))
    with open('data/robust.sha','w') as f:
        for name in ['fit14.py','data/robust.bin']:
            print(hashlib.sha256(Path(name).read_bytes()).hexdigest(),name,file=f)
def run(last=False):
    integrated14.size2=cfg
    integrals.cache_clear();integrals()
    jobs=[]
    if last:
        for line in Path('data/robust.sha').read_text().splitlines():
            val,name=line.split();assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==val
        data=Path('data/robust.bin').read_bytes()
        seq=iter([data[j:j+256] for j in range(0,len(data),256)])
        for key in keysother():
            jobs.append((key,{t:[next(seq) for k in range(4)] for t in ['FE1','hidden']}))
    else:
        for key in keysfinal():jobs.append((key,{t:cases(key,t) for t in tasks}))
    out=[]
    with Pool(4) as pool:
        for i,rows in enumerate(pool.imap(evaluatefit,jobs)):
            out+=rows
            if i%4==0: print(i,flush=True)
    d=pd.DataFrame(out,columns='family seed task method b type error'.split())
    d.to_csv('data/robust.csv' if last else 'data/review.csv',index=False)
    print(d.groupby(['task','method']).error.median().unstack().mul(100).round(6))
    print(d.groupby(['task','method']).error.quantile(.90).unstack().mul(100).round(6))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='prep':prepare()
    else:run(sys.argv[1]=='test')
