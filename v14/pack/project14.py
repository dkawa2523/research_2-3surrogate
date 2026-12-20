"""Uniform rectangular planes. Input flux constant in each cell; output cell-mean T."""
from planar14 import *
from study import form_weights
from scipy.sparse import csr_matrix
def geom(n,m,w,h,k=1):
    return geo(w,h,n*k,m*k)[0]
def fold(n,j,k):
    r=j%(2*n);ind=np.minimum(r,2*n-r)
    # k fine cells per coarse cell or exact continuous projection
    weights=np.sinc(j/(2*n))**2
    if k is not None:weights/=np.sinc(j/(2*n*k))**2
    weights[(ind==n)|((ind==0)&(j!=0))]=0.
    return ind.clip(0,n-1),weights
def grid(size,k):
    n,m,w,h=size
    if k is None:
        i=np.arange(1+int(np.sqrt(q64[-1])*w/np.pi))
        j=np.arange(1+int(np.sqrt(q64[-1])*h/np.pi))
    else:i=np.arange(k*n);j=np.arange(k*m)
    a,u=fold(n,i,k);b,v=fold(m,j,k)
    l=((i[:,None]*np.pi/w)**2+(j*np.pi/h)**2) if k is None else geom(*size,k)
    mask=(l<=q64[-1])&((u[:,None]*v)>0.)
    index=(m*a[:,None]+b)[mask]
    z=(u[:,None]*v)[mask]
    M=csr_matrix((z,(index,np.arange(len(z)))),shape=(n*m,len(z)))
    return l[mask],M
def weights(size,k):
    if k==1:return form_weights(geom(*size).ravel())
    if k=='point':
        n,m,w,h=size
        return form_weights((((np.arange(n)[:,None]*np.pi/w)**2)+(np.arange(m)*np.pi/h)**2).ravel())
    l,M=grid(size,k)
    return np.ascontiguousarray((M@form_weights(l).T).T)
def exactfine(mat,b,size,src,k):
    # independent spatial DCT solve and area restriction: no fold(), weights() or aliases
    n,m,_,_=size
    ls=geom(*size,k)
    G=np.concatenate([fe(*mat,ll,b,scheme='exact') for ll in np.array_split(ls.ravel(),max(1,ls.size//7000))],axis=1)
    res=[]
    for h in src:
        f=np.repeat(np.repeat(h,k,axis=0),k,axis=1)
        u=dctn(f,norm='ortho').ravel()
        a=idctn((G*u).reshape(48,n*k,m*k),axes=(-2,-1),norm='ortho')
        p=a.reshape(48,n,k,m,k).mean(axis=(2,4))
        res.append(dctn(p,axes=(-2,-1),norm='ortho').reshape(48,-1))
    return res
@lru_cache(None)
def proj1():
    size=(32,26,1.8,1.36)
    return weights(size,1),weights(size,4),grid(size,4)
def previous(task):
    key,b,d=task
    mat=mat14(*key)
    t=refs(mat,b,4)
    q=[x.ravel() for x in domain(1)[1]]
    z=[dctn(x,axes=(-2,-1),norm='ortho').reshape(48,-1) for x in t]
    out=[]
    S,S4,(ls,M)=proj1()
    h=(M@fe(*mat,ls,b,scheme='exact').T).T
    for j,f in enumerate(q):
        assert norm(h*f-z[j])/norm(z[j])<1.e-10
    for mode,k,blob in d:
        U,w=dec14(blob,b,k)
        for name,s in [('coarse',S),('fold4',S4)]:
            a=U@(w@s)
            for j,f in enumerate(q):
                out.append([key[1],key[2],b,j,mode,k,name,norm(a*f-z[j])/norm(z[j])])
    return out
def first():
    jobs=[];d=heldrecords()
    for key in holdkeys():
        rows=list(d.loc[d.seed==key[-1],['mode','method','blob']].itertuples(name=None,index=False))
        for b in bb:jobs.append((key,b,rows))
    proj1();out=[]
    with Pool(4) as pool:
        for res in pool.imap(previous,jobs):out+=res
    d=pd.DataFrame(out,columns='family seed b type mode method projected err'.split())
    d.to_csv('data/fold4.csv.gz',index=False,compression='gzip')
    print((100*d[d.projected=='fold4'].groupby(['mode','method']).err.median().unstack()).round(6).to_string())
# independent validation problem with different aspect ratio and heaters
size2=(30,22,2.35,1.77)
def newkeys():return [('layer',f,17200+100*j+i) for j,f in enumerate(['irreg','unseen']) for i in range(8)]
def startnew():
    verifyhold()
    values=[]
    for key in newkeys():
        Y=solve2(mat14(*key),48,'fe')
        values+=[code(Y,k) for k in labels]
    Path('data/new.bin').write_bytes(b''.join(values))
    with open('data/new.sha','w') as f:
        for p in ['project14.py','data/new.bin','new_plan.txt']:
            print(hashlib.sha256(Path(p).read_bytes()).hexdigest(),p,file=f)
    print(len(values),'records fixed')
@lru_cache(None)
def newpreset():
    n,m,w,h=size2
    x=(np.arange(n)[:,None]+.5)/n;y=(np.arange(m)+.5)/m
    src=[.03+np.exp(-58*(x-.29)**2-41*(y-.73)**2)+.7*np.exp(-31*(x-.74)**2-75*(y-.43)**2),
        .025+1.*(abs((x-.44)**2+(y-.57)**2-.24**2)<.018)*(x+y<1.24)]
    return src,[dctn(a,norm='ortho').ravel() for a in src],{key:weights(size2,k) for key,k in [('coarse',1),('point','point'),('fold8',8),('continuous',None)]}
def newjob(task):
    key,b,records=task
    mat=mat14(*key)
    src,fs,S=newpreset()
    ref8=exactfine(mat,b,size2,src,8)
    ref16=exactfine(mat,b,size2,src,16)
    res=[]
    for j,f in enumerate(fs):
        a=ref8[j];y=ref16[j]; ext=y+(y-a)/3
        out=lambda z:[norm(z-e)/norm(e) for e in [a,y,ext]]
        for k,blob in zip(labels,records):
            U,w=dec14(blob,b,k)
            for name,s in S.items():
                pred=U@((w@s)*f)
                res.append([key[1],key[2],b,j,k,name,*out(pred),norm(a-y)/norm(y)])
    return res
def new():
    for line in Path('data/new.sha').read_text().splitlines():
        val,name=line.split();assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==val
    blobs=Path('data/new.bin').read_bytes()
    jobs=[]
    for i,key in enumerate(newkeys()):
        arr=[blobs[256*j:256*(j+1)] for j in range(i*5,i*5+5)]
        for b in [6,22,38]:jobs.append((key,b,arr))
    newpreset();out=[]
    with Pool(3) as pool:
        for i,res in enumerate(pool.imap(newjob,jobs)):
            out+=res
            if i%8==0:print(i,flush=True)
    d=pd.DataFrame(out,columns='family seed b type method projected ref8 ref16 extrap gap'.split())
    d.to_csv('data/new_results.csv',index=False)
    print((100*d.groupby(['method','projected'])[['ref8','ref16','extrap','gap']].median()).round(6).to_string())
if __name__=='__main__':
    import sys
    {'freeze':startnew,'previous':first,'new':new}[sys.argv[1]]()
