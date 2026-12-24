from lab import *
from features9 import *
from pathlib import Path
def check():
    f=np.load(d/'nine.npz');coef=bcoef(f['pts'],f['X'])
    z=np.load(d/'design.npz');pts=z['t'];C=z['C']
    B=axial_basis(pts)@coef;test=axial_basis(queries)@coef
    res=[]
    for k in ['init','density','shield','wall','coupled','scale']:
        for r in ranks:
            u,b=state(pts,k,coef);V,R=np.linalg.qr(C@basis(u,r));pw=V.T@C@B
            tq,_=state(queries,k,coef);t=basis(tq,r)
            err1=np.max(np.abs(B-basis(u,r)@np.linalg.solve(R,pw)))
            err2=np.max(np.abs(test-t@np.linalg.solve(R,pw)))
            res.append([k,r,np.linalg.cond(R),err1,err2])
    df=pd.DataFrame(res,columns='method rank cond train_err test_err'.split())
    df.to_csv(d/'proj.csv',index=False)
    print(df.head(8))
    print('P changes',flush=True)
    begin();em,fn=rs.setup(G,0.,False)
    # Restore exact 3D input and reapply one physical step to verify pressure updates.
    pts=np.array([mid,mid+half*np.array([.2,-.4,-.6,.6,.2,.8]),mid])
    out=[]
    for i,h,P,a,D,S in pts:
        update(P,a,fn)
        em.last=None;src=ext(G,h,D,S,0);em._circuit=lambda _:src
        x=np.broadcast_to((axial_basis(np.array([[i,h,P,a,D,S]]))@coef).reshape(4,12,18,1),(4,12,18,32))
        f,_=fn(media,coil(h),i,'53',tol=2e-8,state=x);out.append(f)
        print(P,a,fn.__globals__['gas'].p,rt.alpha0,rt.t,abs(f).max(),flush=True)
    assert np.max(abs(out[0]-out[2]))<1.e-10
    assert np.max(abs(out[0]-out[1]))>1.e-4
    # Baseline at 3 Pa with original mx3 geometry uses M, phi0 H=28 I=10.7 D=44.5
    pt=[10.7,28.,3.,.32,44.5,0.]
    j,w,v=ref(pt)
    print('baseline',j,w)
if __name__=='__main__':check()
