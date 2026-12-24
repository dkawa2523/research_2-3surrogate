"""After designs are fixed: crossed effects from the union of other designs.
This diagnostic performs no Ar solve and supplies no training data."""
from run_doe import *
def avg(X):
    return np.log(drive_avg(np.exp(X.reshape(-1,4,12,18)[:,0])))
def avglog(X):
    return drive_avg(X.reshape(-1,4,12,18)[:,0])
def units(z):
    return Xmat(z)[:,5:]
def info(z):
    F=Xmat(z);B=F[:,:5];S=null_space(B.T).T@F[:,5:]
    assert np.linalg.matrix_rank(S)==4
    return np.linalg.pinv(S)@S
def main2():
    out=Path('../scores')
    data={k:np.load(d/f'{k}.npz') for k in [*main,'I']}
    assert np.array_equal(data['D']['pts'],data['I']['pts'])
    corners=np.array(list(product([-1.,1.],repeat=4)))
    X=[]
    for z in corners:
        f=data['D'] if z.prod()==-z[0] else data['flip']
        j=np.argmin(np.sum((z4(f['pts'])-z)**2,axis=1));assert np.max(abs(z4(f['pts'])[j]-z))<1e-9
        X.append(f['X'][j])
    X=np.stack(X)
    pairs=list(combinations(range(4),2))
    C=np.array([corners[:,i]*corners[:,j]for i,j in pairs])/16
    g=prior_g()
    hh=units(g[None])[0]
    a=avglog(data['star']['X'])
    diag=.5*(a[1:5]+a[5:])-a[0]
    ix=C@avglog(X)
    target=np.r_[diag,ix/np.sqrt(2)]
    amp=C@avg(X);Main=corners.T@avg(X)/16
    M=np.zeros((4,4))
    for i,v in enumerate(diag):M[i,i]=v
    for (i,j),v in zip(pairs,ix):M[i,j]=M[j,i]=v/2
    l,V=np.linalg.eigh(M);j=abs(l).argmax();g0=Main/np.linalg.norm(Main)
    print('proxy, actual normalized slope, approximate curvature eigenvalues, directions',g,g0,l,V[:,j],abs(g@V[:,j]))
    details=[];summary=[];effects=[]
    for k,f in data.items():
        z=z4(f['pts']);P=info(z)
        pred=Xmat(corners)@f['co']
        ex=C@avg(pred);cx=C@avglog(pred);b=avglog(f['co'])[5:]
        assert np.max(abs(b-P@b))<1e-9
        present=np.min(np.linalg.norm(corners[:,None]-z[None],axis=2),axis=1)<1.e-7
        test=~present
        total=float(f['choose']+f['cpu'])
        for i,(p,q)in enumerate(zip(f['pts'],z)):
            details.append([k,i+1,*p[:4],*q,avg(f['X'])[i]])
        summary.append([k,np.linalg.norm(P@hh)**2,np.linalg.norm(P@target)**2/(target@target),
            np.linalg.norm(target-b),np.linalg.norm(ex-amp),np.linalg.norm(cx-ix),
            np.linalg.norm(Main-corners.T@avg(pred)/16),np.mean(abs(avg(pred)-avg(X))[test]),test.sum(),total,float(f['choose']),float(f['cpu']),np.linalg.cond(Xmat(z)),f['st'][:,1:6].max()])
        for r,(i,j) in enumerate(pairs):
            effects.append([k,'IHpa'[i]+'IHpa'[j],amp[r],ex[r],ix[r],cx[r],P[4+r,4+r]])
    pd.DataFrame(details,columns='key index I H P a x y p w ln_n'.split()).to_csv(out/'plans.csv',index=False)
    pd.DataFrame(effects,columns='key pair true fitted linear_true linear_fit observable'.split()).to_csv(out/'effects.csv',index=False)
    u=pd.DataFrame(summary,columns='key align real_align approx_error mixerror linmixerror slopeerror logn_leftout n_leftout cost choose seconds cond residual'.split())
    print(u.round(5).to_string(index=False))
    print('targets, diag, avglog, logavg',diag,ix,amp)
    print(pd.DataFrame(effects,columns='key pair true fitted linear_true linear_fit observable'.split()).pivot(index='key',columns='pair',values='fitted').round(5))
    u.to_csv(out/'observability.csv',index=False)
    np.savez(out/'diagnostic.npz',direction=g,main=Main,H=M,eig=l,eigvec=V,target=target)
if __name__=='__main__':main2()
