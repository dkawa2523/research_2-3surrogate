"""Geometry and algebra tests only. No model selection."""
from curvature import *
from exam import *
import sys
def audit():
    out=Path('../scores')
    gg=prior_g();np.save(d/'prior_g.npy',gg)
    rtc=np.load(d/'rotate.npz');pts=rtc['pts'];u=z4(pts)
    V=u[1:5]/np.linalg.norm(u[1:5],axis=1,keepdims=True)
    assert np.allclose(V@V.T,np.eye(4))
    L=info(u);H=units(gg[None,:])[0]
    assert np.linalg.norm(L@H-H)<1e-12
    fake=(u@V[1])*(u@gg);assert abs(fake).max()<1e-12
    v=.5*(V[0]+V[1]);bad=(v@V[1])*(v@gg)
    assert abs(bad-.25)<1e-12
    a=np.load(d/'old.npz');co=a['co']
    assert abs(co[9:]).max()<1e-12
    reg=np.load(d/'oldprior.npz')
    assert abs(a['X']-reg['X']).max()<1e-10
    print('blind product on 9, on v',abs(fake).max(),bad)
    check=[]
    for key in ['D','I','D9']:
        x,rec=optimal.select(key)
        assert np.max(abs(x-z4(np.load(d/f'{key}.npz')['pts'])))<1e-8
        grid=np.array(list(product([-1.,-.5,0.,.5,1.],repeat=4)))
        X=optimal.features(grid,key!='D9')
        A=optimal.features(x,key!='D9')
        q=0 if key=='D9'else .01
        def score(N):
            if key=='I':return -np.trace(np.linalg.inv(N),axis1=-2,axis2=-1)
            return np.linalg.slogdet(N)[1]
        M=A.T@A+q*np.eye(A.shape[1])
        cand=X[~np.any(np.all(grid[:,None,:]==x[None],axis=-1),axis=1)]
        dif=[np.max(score(M[None]-a[None,:,None]*a[None,None,:]+cand[:,:,None]*cand[:,None,:])-score(M))for a in A]
        assert max(dif)<1e-7
        check.append([key,score(M),max(dif),len(cand)*9])
    pd.DataFrame(check,columns='key score max_delta exchanges'.split()).to_csv(out/'swaps.csv',index=False)
    print('exchange check',check)
    r=np.load(out/'diagnostic.npz');m=r['main'];m=m/np.linalg.norm(m)
    print('cos proxy vs slope',gg@m)
    for k in ['old','rotate','D','D9','tiltD','flip','star','half']:
        f=np.load(d/f'{k}.npz');co=f['co']
        err=abs(Xmat(z4(f['pts']))@co-f['X'].reshape(9,-1)).max()
        assert err<1e-12
        u=model(single,co)[0]
        test=np.max(abs((np.eye(len(u))-u@np.linalg.pinv(u))@(Xmat(z4(single))@co)))
        print(k,'interpolation max error',err,'B outside U',test)
if __name__=='__main__':audit()
