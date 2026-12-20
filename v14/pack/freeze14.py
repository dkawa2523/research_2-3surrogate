from inputs14 import *
from physics import observations,weight,pack,M,B
from compact13 import simple
from fast13 import encode
from scipy.optimize import nnls
import hashlib
ind=np.maximum.outer(np.arange(48),np.arange(48))
edge=B[:-1]
@lru_cache(None)
def basis(n,k):
    _,la,V,s=cyl(n)
    return np.ascontiguousarray(s[:,None]*V[:,:k+1]),(load(n)*s@V)[:k+1],la[1:k+1]
def native(Y,section='nodal',k=1):
    w,Q,L=basis(Y.shape[1],k)
    t=(Y@w).T.copy()
    m=t[0]/Q[0]
    if section=='layer':
        Ta,Tb=t[1:,:-1,None],t[1:,1:,None]
        C=np.zeros((k,48,16))
        C[:,:-1]=((2*Ta+Tb)/6)*edge
        C[:,1:]+=((Ta+2*Tb)/6)*edge
    else:C=t[1:,:,None]*B
    X=m[ind]@C
    y=(Q[1:,None]*m-t[1:])/L[:,None]
    return pack(m,nnls(X.reshape(-1,16),y.ravel())[0])
common=['old7','old1','v13','v13seven','nodenative','native1','native7']
known=['old7B','v13B']
def records():
    d=pd.read_csv('data/keys.csv');data=np.load('data/raw.npy',mmap_mode='r')
    start=0
    for r in d.itertuples():
        Y=data[start:start+48*r.n].reshape(48,r.n);start+=48*r.n
        yield r,Y
    assert start==len(data)
def freeze():
    logs=[];blocks=[];meta=[]
    for r,Y in records():
        y=Y@to96(r.n)
        (m,G,X,yy),t,sd,cz,cq,rho,sigma,a0,eta=weight(y)
        meta.append([r.idx,rho,sigma,eta/a0,(m[:-1]-m[1:]).min()])
        def store(label,b,byt):
            vals=np.frombuffer(byt,'<f4')
            assert len(byt)==256 and np.isfinite(vals).all()
            logs.append([len(logs),r.idx,label,b,min(vals[:47]-vals[1:48])>0 and vals[47]>0])
            blocks.append(byt)
        for label,buf in zip(common,[simple(y,None,7,False),simple(y,None,1,False),encode(y),simple(y,None,7,True),
                       native(Y),native(Y,r.section),native(Y,r.section,7)]):
            store(label,-1,buf)
        for b in depths:
            store('old7B',b,simple(y,b,7,False))
            store('v13B',b,encode(y,b))
    d=pd.DataFrame(logs,columns='slot idx method b valid'.split())
    d.to_csv('data/index.csv',index=False)
    pd.DataFrame(meta,columns='idx rho estimated gamma minR'.split()).to_csv('data/forecast.csv',index=False)
    Path('data/frozen.bin').write_bytes(b''.join(blocks))
    with open('data/seal.txt','w') as f:
        for fn in ['data/frozen.bin','data/index.csv','data/forecast.csv','data/keys.csv','data/raw.npy','protocol.txt','inputs14.py','freeze14.py','physics.py','compact13.py','fast13.py','fixed.py','targets13.py','study.py','heat.py']:
            print(hashlib.sha256(Path(fn).read_bytes()).hexdigest(),fn,file=f)
    print(d.groupby('method').valid.agg(['sum','size']))
def check(include_raw=True):
    for line in Path('data/seal.txt').read_text().splitlines():
        sha,fn=line.split()
        if fn=='data/raw.npy' and not include_raw:continue
        assert hashlib.sha256(Path(fn).read_bytes()).hexdigest()==sha,fn
if __name__=='__main__':freeze();check()
