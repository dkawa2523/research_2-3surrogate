from hold14 import *
from heat import geo
@lru_cache(None)
def domain(k):
    l,_,_=geo(1.8,1.36,32*k,26*k)
    l0,x,y=geo(1.8,1.36,32,26)
    S=[.025+np.exp(-42*((x-.68)**2+(y-.24)**2)),.015+1.*((abs(y-.22-.54*x)<.07)&(x>.12)&(x<.86))]
    src=np.stack([np.repeat(np.repeat(h,k,0),k,1) for h in S])
    f=dctn(src,axes=(-2,-1),norm='ortho')
    return l,f
def real(a,f,k):
    # average each k by k group of subcells onto one output plane grid cell.
    y=idctn(a.reshape(48,32*k,26*k)*f,axes=(-2,-1),norm='ortho')
    return y.reshape(48,32,k,26,k).mean(axis=(2,4))
def refs(mat,b,k):
    l,f=domain(k)
    h=fe(*mat,l,b,scheme='exact')
    return [real(h,src,k) for src in f]
def verifyhold():
    check(False)
    for line in Path('data/hold.sha').read_text().splitlines():
        val,name=line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==val,name
def heldrecords():
    d=pd.read_csv('data/hold.csv');data=Path('data/hold.bin').read_bytes()
    d['blob']=[data[i*256:(i+1)*256] for i in d.slot]
    return d
def task(args):
    key,b,g=args
    mat=mat14(*key)
    l,ff=domain(1);s=__import__('study').form_weights(l.ravel())
    truth={k:refs(mat,b,k) for k in [1,2,4]}
    if key[-1]%100<2 and b in [2,26,42]:truth[8]=refs(mat,b,8)
    out=[];checks=[]
    for i in range(2):
        a=truth[1][i];h=truth[2][i];z=truth[4][i]
        ex=norm(z-truth[8][i])/norm(truth[8][i]) if 8 in truth else None
        checks.append([key[1],key[2],b,i,norm(a-z)/norm(z),norm(h-z)/norm(z),ex])
    for ix,mode,k,blob in g:
        U,w=dec14(blob,b,k);u=U@(w@s)
        for i,f in enumerate(ff):
            P=real(u,f,1)
            es=[norm(P-v[i])/norm(v[i]) for v in truth.values()]
            out.append([ix,key[1],key[2],b,i,mode,k,*es,None if len(es)==3 else es[-1]][:11])
    return out,checks
def main():
    verifyhold()
    g=heldrecords();jobs=[]
    for key in holdkeys():
        d=g[g.seed==key[-1]]
        for b in bb:jobs.append((key,b,list(d[['slot','mode','method','blob']].itertuples(name=None,index=False))))
    out=[];checks=[]
    with Pool(4) as pool:
        for i,(r,c) in enumerate(pool.imap(task,jobs)):
            out+=r;checks+=c
            if i%40==0:print(i,flush=True)
    df=pd.DataFrame(out,columns='slot family seed b type mode method ref1 ref2 ref4 ref8'.split())
    df.to_csv('data/test_hold.csv.gz',compression='gzip',index=False)
    dx=pd.DataFrame(checks,columns='family seed b type gap14 gap24 gap48'.split())
    dx.to_csv('data/target_check.csv',index=False)
    print('grid differences',dx.groupby('type')[['gap14','gap24','gap48']].median()*100)
    for e in ['ref1','ref4']:
        print(e, (df.groupby(['mode','method'])[e].median().unstack()*100).round(6).to_string(),flush=True)
if __name__=='__main__':main()
