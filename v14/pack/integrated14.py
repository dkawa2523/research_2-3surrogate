"""Independent continuum benchmark by integrating cosine functions on each cell."""
from project14 import *
from scipy.sparse import csr_matrix
from scipy.fft import dct
def overlaps(n,L,cap):
    # integral of orthonormal Fourier functions on each cell in unit interval
    j=np.arange(1,1+int(L*np.sqrt(cap)/np.pi))
    D=np.diff(np.sin(np.arange(n+1)[:,None]*np.pi*j/n),axis=0)*np.sqrt(2*n)/(np.pi*j)
    A=dct(np.column_stack([np.full(n,n**(-.5)),D]),norm='ortho',axis=0)
    # exact overlaps are one-sparse (or zero). check directly before reducing.
    row=np.argmax(abs(A),axis=0);coeff=A[row,np.arange(A.shape[1])]
    A[row,np.arange(A.shape[1])]=0.
    assert abs(A).max()<1e-10
    return row,coeff**2,(np.arange(len(row))*np.pi/L)**2
caps=[2.e5,8.e5,3.2e6]
@lru_cache(None)
def integrals():
    n,m,w,h=size2
    i,x,p=overlaps(n,w,caps[-1]);j,y,q=overlaps(m,h,caps[-1])
    l=p[:,None]+q;t=x[:,None]*y
    idx=m*i[:,None]+j
    batches=[]
    for low,top in zip([-1]+caps,caps):
        mask=(l>low)&(l<=top)&(t>1.e-28)
        a,ix,v=l[mask],idx[mask],t[mask]
        for s in range(0,len(a),10000):
            sel=slice(s,s+10000)
            R=csr_matrix((v[sel],(ix[sel],np.arange(len(v[sel])))),shape=(n*m,len(v[sel])))
            batches.append((top,a[sel],R))
    return batches
def direct_integrated(mat,bs):
    # exact vertical dynamic stiffness. factor all sheets once per spectral value.
    m,a=mat;R=m[:-1]-m[1:]
    res=np.zeros((len(bs),48,size2[0]*size2[1]));out={}
    for cap,L,H in integrals():
        x=np.sqrt(R[:,None]*a[:,None]*L);x[x==0]=1.e-15
        u=x/R[:,None]
        D0=u/np.tanh(x);sub=-u/np.sinh(x)
        F=np.zeros((48,len(L)))
        F[:-1]=D0;F[1:]+=D0;F[-1]+=1/m[-1]
        r=np.empty_like(sub)
        for i in range(47):
            r[i]=sub[i]/F[i];F[i+1]-=sub[i]*r[i]
        for j,b in enumerate(bs):
            g=np.zeros_like(F);g[b]=1.
            for i in range(b,47):g[i+1]=-g[i]*r[i]
            g/=F
            for i in range(46,-1,-1):g[i]-=g[i+1]*r[i]
            res[j]+=(H@g.T).T
        out[cap]=res.copy()
    return out
def record(args):
    key,blobs=args;bs=[6,22,38]
    mat=mat14(*key)
    ref=direct_integrated(mat,bs);_,fs,S=newpreset()
    rows=[]
    for j,b in enumerate(bs):
        for ix,f in enumerate(fs):
            a,h,z=[ref[c][j]*f for c in caps]
            for k,blob in zip(labels,blobs):
                U,w=dec14(blob,b,k)
                for name,weight in S.items():
                    v=U@((w@weight)*f)
                    rows.append([key[1],key[2],b,ix,k,name,norm(v-z)/norm(z),norm(h-z)/norm(z),norm(a-z)/norm(z)])
    return rows
def main():
    blobs=Path('data/new.bin').read_bytes()
    jobs=[]
    for i,key in enumerate(newkeys()):
        jobs.append((key,[blobs[256*j:256*(j+1)] for j in range(i*5,i*5+5)]))
    print(sum(len(v) for cap,v,R in integrals()),flush=True);newpreset();out=[]
    with Pool(4) as pool:
        for i,res in enumerate(pool.imap(record,jobs)):
            out+=res;print(i,flush=True)
    d=pd.DataFrame(out,columns='family seed b type method projected spectral change8 change2'.split())
    d.to_csv('data/spectral.csv',index=False)
    print((100*d.groupby(['method','projected'])[['spectral','change8','change2']].median()).round(7).to_string())
if __name__=='__main__':main()
