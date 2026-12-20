from model import *
from scipy.fft import dctn
from scipy.linalg import eigh
def targets():
    a,b=24,18
    x,y=np.meshgrid((np.arange(a)+.5)/a,(np.arange(b)+.5)/b,indexing='ij')
    i,j=np.mgrid[:a,:b]
    grid=lambda w,h:(2*a/w*np.sin(np.pi*i/(2*a)))**2+(2*b/h*np.sin(np.pi*j/(2*b)))**2
    arr=[]
    def add(k,l,f):
        f=dctn(f,norm='ortho').ravel()
        f[abs(f)<1.e-12]=0.
        arr.append((k,l.ravel(),f))
    l=grid(2.1,1.5)
    add('constant',l,np.ones_like(x))
    add('matched',grid(2*a*np.sin(np.pi/(2*a))/np.sqrt(mu),2*b*np.sin(np.pi/(2*b))/np.sqrt(mu)),1+.45*np.cos(np.pi*x)+.35*np.cos(np.pi*y))
    add('spot',l,.03+np.exp(-48*(x-.72)**2-76*(y-.26)**2))
    add('strip',l,.02+((np.abs(y-.21-.53*x)<.063)&(x>.15)&(x<.86)))
    mask=(((x-.56)**2+(y-.43)**2>.18**2)&~((x<.27)&(y>.65)))
    ids=np.full(mask.shape,-1);ids[mask]=np.arange(mask.sum());A=np.zeros((mask.sum(),)*2)
    for axis,h in [(0,2.05/a),(1,1.3/b)]:
        z=np.moveaxis(ids,axis,0);u,v=z[:-1],z[1:];ok=(u>=0)&(v>=0)
        I,J=u[ok],v[ok];A[I,J]=A[J,I]=-1/h**2
    A[np.diag_indices(len(A))]=-A.sum(1)
    la,E=eigh(A);la[0]=0.
    arr.append(('mask',la,(.01+np.exp(-55*(x-.81)**2-45*(y-.6)**2))[mask]@E))
    return arr
def check():
    for line in Path('data/seal.txt').read_text().splitlines():
        val,name=line.split();assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==val
def unpack(x):return tuple(np.split(x,[n-1,2*n-1]))
def main():
    check()
    pairs=np.load('data/pairs.npy')
    d=pd.read_csv('data/pre.csv')
    arr=targets()
    z=np.concatenate([l for _,l,f in arr])
    delta=[];records=[]
    for r,(x,y) in zip(d.itertuples(),pairs):
        a,b=unpack(x),unpack(y);index=r.depth
        u,v=solve(a,z,index),solve(b,z,index)
        off=0
        for name,l,f in arr:
            U,W=u[:,off:off+len(l)]*f,v[:,off:off+len(l)]*f
            off+=len(l)
            frac=abs(f[0])/norm(f)
            pred=frac*r.predicted
            lower=contrast(U,W)
            assert lower>=pred-1.e-10
            radius=norm(U-W)/2
            if name=='constant':assert abs(lower-r.predicted)<1.e-9
            if name=='matched':
                assert np.allclose(np.unique(l[abs(f)>1.e-9]).max(),mu)
                assert contrast(U[0],W[0])<1.e-10
            records.append([r.pair,name,frac,pred,lower,radius,contrast(U[0],W[0]),contrast(U[index],W[index]),norm(U-W),norm(U),norm(W)])
    out=pd.DataFrame(records,columns='pair target eta bound verified radius surface source diff norm1 norm2'.split())
    m=out.merge(d,on='pair')
    m.to_csv('data/output.csv.gz',index=False,compression='gzip')
    w=m.groupby(['kind','eps','d','depth','target'])[['bound','verified','radius','surface','source','eta','actual']].median()
    w.to_csv('data/medians.csv')
    print(len(m),m.groupby('target').eta.first())
    print(w.reset_index().query('d==8 and depth==31 and (eps==1.e-6 or kind=="two")').round(7).to_string(index=False))
    print('min gap',np.min(m.verified-m.bound))
if __name__=='__main__':main()
