from project14 import *
def evaluate(op,h,S):
    f=dctn(h,norm='ortho').ravel()
    U,w=op
    return U@idctn(((w@S)*f).reshape(-1,*h.shape),axes=(-2,-1),norm='ortho').reshape(len(w),-1)
def times():
    verifyhold()
    rng=np.random.default_rng(4811);src,fs,S=newpreset()
    tgeom=[]
    for it in range(16):
        for k in [1,'point',8,None]:
            t=ns();s=weights(size2,k);dt=ns()-t
            tgeom.append([it,str(k),dt/1.e6,s.nbytes])
    pre=pd.DataFrame(tgeom,columns='rep k ms bytes'.split())
    pre.to_csv('data/geom.csv',index=False)
    print('geometry',pre.groupby('k').ms.median())
    X=[];times=[]
    for key in newkeys():
        mat=mat14(*key)
        Y=solve2(mat,48,'fe');X.append((mat,Y))
    for i in range(-15,240):
        j=i%16;mat,Y=X[j];h=src[i%2];b=[6,22,38][i%3]
        for k in rng.permutation(labels):
            for pp in rng.permutation(['coarse','continuous']):
                pre=S[pp]
                t=ns();raw=code(Y,k);t1=ns()
                op=dec14(raw,b,k);t2=ns()
                y=evaluate(op,h,pre)
                t3=ns()
                if i>=0:times.append([i,j,k,pp,*[v/1000 for v in (t1-t,t2-t1,t3-t2,t3-t1,t3-t)]])
    d=pd.DataFrame(times,columns='rep case method map save prepare warm predict total'.split())
    d.to_csv('data/bench.csv',index=False)
    print(d.groupby(['method','map'])[['save','prepare','warm','predict','total']].median().round(2))
def interval(a,b):
    n=len(a);r=np.random.default_rng(1879);h=n//2
    ix=np.c_[r.integers(h,size=(3000,h)),r.integers(h,n,size=(3000,h))]
    return [100*(1-np.median(a)/np.median(b)),*np.percentile(100*(1-np.median(a[ix],(1,2))/np.median(b[ix],(1,2))),[2.5,97.5])]
def compare():
    d=pd.read_csv('data/finer.csv')
    def field(k,v,ref='ref32'):
        mask=(d.method==k)&(d.projected==v)
        return d.loc[mask].sort_values(['seed','b','type'])[ref].values.reshape(16,6)
    out=[]
    for ref in ['ref16','ref32','ext32']:
        for m in labels:
            for h,k in [('old7','continuous'),('v13','continuous'),('native1','continuous'),('native7','continuous'),(m,'coarse')]:
                if (m,'continuous')==(h,k):continue
                a=field(m,'continuous',ref);b=field(h,k,ref)
                out.append([ref,m,h,k,*interval(a,b),np.mean(a<b),100*np.median(a),100*np.median(b),100*np.quantile(a,.9)])
    a=pd.DataFrame(out,columns='ref method baseline map gain lo hi wins value base p90'.split());a.to_csv('data/comp.csv',index=False)
    print(a.query('ref=="ref32" and method in ["native1","unpooled"]').round(6).to_string(index=False))
    print(100*d.query('projected=="continuous"').groupby(['type','method'])[['ref32','ext32','gap32']].median())
if __name__=='__main__':times();compare()
