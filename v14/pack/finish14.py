"""Exploratory: exact continuous depth using inferred, quantized coefficients.
Independent layer integration, matched-grid and refined references in other scripts.
"""
from integrated14 import *
from budget14 import evaluate
def analytic(blob,b):
    return compile_op(fe(*unwhole(blob),q64,b,scheme='exact'))
def compare(task):
    key,rec=task
    V,fs,S=newpreset()
    bs=[6,22,38]
    bench=direct_integrated(mat14(*key),bs)[caps[-1]]
    vals=[]
    for ix,b in enumerate(bs):
        for name,op in [('analytic',analytic(rec,b)),('element',dec14(rec,b,'unpooled'))]:
            for j,f in enumerate(fs):
                z=bench[ix]*f;U,w=op
                val=U@((w@S['continuous'])*f)
                exact=evaluate(op,V[j],S['continuous'])
                test=dctn(exact.reshape(48,30,22),axes=(-2,-1),norm='ortho').reshape(48,-1)
                assert norm(test-val)/norm(val)<1.e-12
                vals.append([key[1],key[2],b,j,name,norm(val-z)/norm(z),abs(val[:,0]-z[:,0]).max()/abs(z[:,0]).max(),abs(idctn(val.reshape(48,30,22),axes=(-2,-1),norm='ortho').max()/idctn(z.reshape(48,30,22),axes=(-2,-1),norm='ortho').max()-1)])
    return vals
def second():
    inp=heldrecords().query('method=="unpooled"')
    rows=[];S=weights((32,26,1.8,1.36),4);q=domain(1)[1].reshape(2,-1)
    l,M=grid((32,26,1.8,1.36),4)
    for key in holdkeys():
        mat=mat14(*key)
        for b in bb:
            H=(M@fe(*mat,l,b,scheme='exact').T).T
            for row in inp[inp.seed==key[2]].itertuples():
                U,w=analytic(row.blob,b);pred=U@(w@S)
                for j,f in enumerate(q):
                    rows.append([row.mode,row.family,row.seed,b,j,norm((H-pred)*f)/norm(H*f)])
    z=pd.DataFrame(rows,columns='mode family seed b type error'.split())
    z.to_csv('data/post_hold.csv',index=False)
    print(z.groupby('mode').error.median()*100)
def timecheck(inp):
    times=[];rng=np.random.default_rng(4415)
    src,fs,S=newpreset()
    for i in range(-12,240):
        Y,blob=inp[i%16];b=[6,22,38][i%3]
        for method in rng.permutation(['old7','v13','native1','unpooled','analytic']):
            t=ns();r=code(Y,'unpooled' if method=='analytic' else method);t1=ns()
            op=analytic(r,b) if method=='analytic' else dec14(r,b,method)
            t2=ns();p=evaluate(op,src[i%2],S['continuous']);t3=ns()
            if i>=0:times.append([i,method,(t1-t)/1000,(t2-t1)/1000,(t3-t2)/1000,(t3-t1)/1000,(t3-t)/1000])
    z=pd.DataFrame(times,columns='i method save prepare warm predict total'.split())
    z.to_csv('data/post_timing.csv',index=False)
    print(z.groupby('method').median().round(2))
def main():
    blobs=Path('data/new.bin').read_bytes()
    jobs=[(key,blobs[(5*i+4)*256:(5*i+5)*256]) for i,key in enumerate(newkeys())]
    inputs=[(solve2(mat14(*key),48,'fe'),blob) for key,blob in jobs]
    assert all(whole(y)==blob for y,blob in inputs)
    newpreset();integrals()
    out=[]
    with Pool(4) as pool:
        for rows in pool.imap(compare,jobs):out+=rows
    z=pd.DataFrame(out,columns='family seed b type method err meanprofile peak'.split())
    z.to_csv('data/post.csv',index=False)
    print(z.groupby('method')[['err','meanprofile','peak']].median()*100,flush=True)
    second()
    timecheck(inputs)
if __name__=='__main__':main()
