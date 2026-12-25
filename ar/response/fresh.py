import subprocess
from tailfit import *
from score import detail,norm2,norm3
def inputs():
    rng=np.random.default_rng(52171)
    A=rng.uniform([-.95,-.95,.58,.78,.82],[.95,.95,.999,.999,.999],(4,5))
    A[:,3:]*=np.array(list(it.product([-1,1],repeat=2)))
    B=rng.uniform([-.98,-.98,.865,-.78,.945],[.98,.98,.999,-.36,.999],(4,5))
    v=np.vstack([A,B]);return np.stack([v*[1.,1.,.5,.5,.5],v],1).reshape(-1,5)
def predictions(A):
    for k,j,n,t,f in trial(A):
        if j==15 or k=='Taylor' and j in [3,5]:yield k,j,n,t,f
    for kind in ['C','H','state']:
        yield from predict_tail(A,kind)
def freeze():
    A=inputs();rows=[];field=[]
    assert np.linalg.norm(A[:,None]-design(151),axis=2).min()>.1
    for k,j,n,t,f in predictions(A):
        tic=time.process_time();X=f()
        u=read_n(np.exp(X[:,0]));dt=time.process_time()-tic
        p=t+dt+(0 if k.startswith('pure') else float(bank()['cpu']))
        for l,(a,c) in enumerate(zip(A,u)):rows.append([k,j,n,p,l,*a,c])
        field.append([k,j,digest(X)])
    pd.DataFrame(rows,columns='arm step calls cpu id q b d s v C'.split()).to_csv('newpred.csv',index=False)
    pd.DataFrame(field,columns='arm step sha'.split()).to_csv('neweq.csv',index=False)
def verify():
    from truth import one
    subprocess.run(['sha256sum','--quiet','-c','new.sha256'],check=True)
    work=[(g,j+70,a) for g in ('M','V') for j,a in enumerate(inputs()) if not (ROOT/f'ref/{g}{j+70}.npz').exists()]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context('fork')) as ex:
        for x in ex.map(one,work):print(x,flush=True)
def score_new():
    for path in ['prior.sha256','new.sha256']:
        subprocess.run(['sha256sum','--quiet','-c',path],check=True)
    a=inputs();D={};z={};hh=pd.read_csv('neweq.csv').set_index(['arm','step'])
    for g in ['M','V']:
        ns=[]
        for j,t in enumerate(a):
            d=np.load(ROOT/f'ref/{g}{j+70}.npz')
            np.testing.assert_allclose(d['a'],t);y=d['y']
            assert np.max(abs(y[1:6]))<2.e-7 and abs(y[7])<2.e-8
            ns.append(d['x'][0])
        D[g]=np.stack(ns)
        u,v,h,eta,_=detail(D[g])
        for name,val in zip(['half','full','H','eta'],[u,v,h,eta]):z[g+name]=val
    A=pd.DataFrame(z);A.to_csv('results/newtruth.csv',index=False)
    print(A.round(4))
    M=D['M'];sd=detail(M)[-1]
    budget=pd.read_csv('newpred.csv').groupby(['arm','step']).cpu.first()
    rows=[];each=[]
    for k,j,n,t,f in predictions(a):
        X=f()
        assert digest(X)==hh.loc[k,j].sha
        N=np.exp(X[:,0]);U,V,H,_,dd=detail(N)
        errh=abs(H-A.VH);errc=(abs(U-A.Vhalf)+abs(V-A.Vfull))/2
        hits=(U*V*A.Vhalf*A.Vfull>0)
        rows.append([k,j,n,budget.loc[k,j],errc.mean(),errh.mean(),abs(H-A.MH).mean(),errh[:4].mean(),errh[4:].mean(),hits.sum(),100*(norm3(N-M)/norm3(M)).mean(),100*(norm2(sd-dd)/norm2(sd)).mean()])
        for i,h in enumerate(H):each.append([k,j,i,U[i],V[i],h,errh[i],errc[i],bool(hits[i])])
    L=pd.DataFrame(rows,columns='arm step calls cpu C_err H_err M_err H_box H_opposed hits n dN1'.split())
    print(L.round(5).to_string(index=False))
    L.to_csv('results/new_summary.csv',index=False)
    pd.DataFrame(each,columns='arm step ray half full H errH errC hit'.split()).to_csv('results/new_rays.csv',index=False)
if __name__=='__main__':
    if len(sys.argv)==1:freeze()
    elif sys.argv[1]=='verify':verify()
    else:score_new()
