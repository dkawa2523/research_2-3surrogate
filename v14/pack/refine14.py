"""Second refinement check. Restriction by direct block averaging, streamed over z."""
from project14 import *
@lru_cache(None)
def spatial(k):
    n,m,_,_=size2
    src,_,_=newpreset()
    return [dctn(np.repeat(np.repeat(y,k,0),k,1),norm='ortho') for y in src]
def fine32(mat,b,k):
    n,m,_,_=size2
    L=geom(*size2,k)
    G=np.empty((48,L.size))
    for i in range(0,L.size,7500):
        sel=slice(i,i+7500)
        G[:,sel]=fe(*mat,L.ravel()[sel],b,scheme='exact')
    v=[]
    for f in spatial(k):
        a=np.empty((48,n,m))
        for j in range(0,len(a),3):
            z=idctn(G[j:j+3].reshape(3,n*k,m*k)*f,axes=(-2,-1),norm='ortho')
            a[j:j+3]=z.reshape(3,n,k,m,k).mean(axis=(2,4))
        v.append(dctn(a,axes=(-2,-1),norm='ortho').reshape(48,-1))
    return v
def test(task):
    key,b,records=task;mat=mat14(*key)
    _,fs,S=newpreset()
    a=fine32(mat,b,16);z=fine32(mat,b,32)
    r=[]
    for j,f in enumerate(fs):
        ext=z[j]+(z[j]-a[j])/3
        for k,blob in zip(labels,records):
            U,w=dec14(blob,b,k)
            for name,s in S.items():
                v=U@((w@s)*f)
                r.append([key[1],key[2],b,j,k,name,norm(v-a[j])/norm(a[j]),norm(v-z[j])/norm(z[j]),norm(v-ext)/norm(ext),norm(a[j]-z[j])/norm(z[j])])
    return r
def main():
    verifyhold()
    blobs=Path('data/new.bin').read_bytes()
    jobs=[]
    for i,key in enumerate(newkeys()):
        arr=[blobs[256*j:256*(j+1)] for j in range(i*5,i*5+5)]
        for b in [6,22,38]:jobs.append((key,b,arr))
    newpreset();out=[]
    with Pool(4) as pool:
        for i,res in enumerate(pool.imap(test,jobs)):
            out+=res
            if i%4==0:print(i,flush=True)
    d=pd.DataFrame(out,columns='family seed b type method projected ref16 ref32 ext32 gap32'.split())
    d0=pd.read_csv('data/new_results.csv')
    assert np.max(abs(d.ref16-d0.ref16))<1.e-10
    d.to_csv('data/finer.csv',index=False)
    print((100*d.groupby(['method','projected'])[['ref16','ref32','ext32','gap32']].median()).round(6).to_string())
if __name__=='__main__':main()
