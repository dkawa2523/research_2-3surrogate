"""Separate validation on fresh layer models. See hold_plan.txt."""
from score14 import *
from scipy.linalg import solve_banded
from scipy.fft import dctn,idctn
from time import perf_counter_ns as ns
def estimate(Y):
    # One radial mode besides the mean. Exact least squares of the element balances;
    # unconstrained first, then clip unphysical negative conductances (ablation).
    V,q,lam=basis(Y.shape[1],1)
    t=(Y@V).T
    m=t[0]/q[0];u=t[1]/q[1]
    a,b=u[:-1],u[1:]
    v=(a-b)/(m[:-1]-m[1:])
    rhs=np.empty(48);rhs[0]=1-v[0];rhs[1:-1]=v[:-1]-v[1:];rhs[-1]=v[-1]-u[-1]/m[-1]
    lo=(2*a+b)/6;hi=(a+2*b)/6
    D=np.zeros((3,47));D[1]=lo*lo+hi*hi;D[2,:-1]=D[0,1:]=hi[:-1]*lo[1:]
    x=solve_banded((1,1),D,lo*rhs[:-1]+hi*rhs[1:],check_finite=False)/lam[0]
    return m,x
def whole(Y):
    m,a=estimate(Y)
    a=a.clip(min=0.)
    lim=max(1.e-16,a.max())
    scaled=np.rint(m*(16777215/m[0])).astype('<u4').view('u1').reshape(-1,4)[:,:3]
    return np.array([m[0],lim],dtype='<f8').tobytes()+scaled.tobytes()+np.rint(a*(65535/lim)).astype('<u2').tobytes()+b'\0\0'
def unwhole(blob):
    s,t=np.frombuffer(blob,'<f8',2)
    z=np.zeros((48,4),dtype='u1')
    z[:,:3]=np.frombuffer(blob,'u1',144,16).reshape(48,3)
    return z.view('<u4').ravel()*(s/16777215),np.frombuffer(blob,'<u2',47,160)*(t/65535)
def dec14(blob,b,k):
    if k=='unpooled':return compile_op(fe(*unwhole(blob),q64,b))
    return reconstruct(blob,b,k in ['native1','native7'])
def examples(key):
    mat=mat14(*key)
    for mode,Y,*_ in cg_snapshots(mat):
        if mode in ['cg2','cg3','cg4','cg6']:yield mode,Y
    for n in [24,96]:
        yield 'r'+str(n),solve2(mat,n,'fe')
    yield 'r192z4',solve2(mat,192,'fe',4)
def code(Y,k):
    if k=='unpooled':return whole(Y)
    if k=='native1':return native(Y,'layer',1)
    if k=='native7':return native(Y,'layer',7)
    y=Y if Y.shape[1]==96 else Y@to96(Y.shape[1])
    if k=='v13':return encode(y)
    if k=='old7':return simple(y,None,7,False)
    raise ValueError(k)
def holdkeys():
    return [('layer',fam,16200+100*j+i) for j,fam in enumerate(['irreg','unseen']) for i in range(12)]
labels=['old7','v13','native1','native7','unpooled']
bb=[2,10,18,26,34,42]
def hold():
    rows=[];blobs=[]
    for key in holdkeys():
        for name,Y in examples(key):
            for k in labels:
                blob=code(Y,k)
                assert len(blob)==256
                rows.append([len(blobs),*key,name,k,int((estimate(Y)[1]<0).sum())]);blobs.append(blob)
    d=pd.DataFrame(rows,columns='slot section family seed mode method negatives'.split())
    d.to_csv('data/hold.csv',index=False)
    Path('data/hold.bin').write_bytes(b''.join(blobs))
    with open('data/hold.sha','w') as f:
        for fn in ['data/hold.csv','data/hold.bin','hold14.py','hold_plan.txt']:
            print(hashlib.sha256(Path(fn).read_bytes()).hexdigest(),fn,file=f)
    print(d.groupby('mode').negatives.median())
if __name__=='__main__':hold()
