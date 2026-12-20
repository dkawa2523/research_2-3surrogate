"""Robustness against a simple physical prior. Post-hoc. Same LS with known public box, diagonal preconditioning."""
from stream import *
from scipy.optimize import lsq_linear
from scipy.linalg import qr
def bounded(u,d):
    x=np.zeros((n,nr,3*n-1));i=np.arange(n-1);j=np.arange(n)
    x[i,:,i]=u[:-1]-u[1:];x[i+1,:,i]=u[1:]-u[:-1]
    x[j,:,n-1+j]=u;x[j,:,2*n-1+j]=u*L
    X=x.reshape(n*nr,-1);sv=norm(X,axis=0)
    b=rhs(q,0)
    Q,R=qr(X/sv,mode='economic')
    l,h=ranges(d)
    result=lsq_linear(R,Q.T@b,bounds=(l*sv,h*sv),method='bvls',tol=1.e-13,max_iter=1000)
    assert result.success
    return tuple(np.split(result.x/sv,[n-1,2*n-1]))
def compare(key):
    seed,d=key
    j=np.arange(1,nr);r=(np.arange(nr)+.5)/nr
    off=-nr*j/np.sqrt(r[1:]*r[:-1])
    T=sp.diags([off,nr*(np.r_[j,0]+np.r_[0,j])/r,off],[-1,0,1])
    f=rhs(s*(.05+(r>.65)),0)
    m=props(seed,d);M=joint(m,T);exact=(solve(m)*q)@V.T
    _,x,g=targets()[-1];ref=solve(m,x,31)*g
    res=[]
    for tol in [0,1.e-4,1.e-6,1.e-8]:
        if tol:
            sol,info=cg(M,f,rtol=tol,atol=0.);assert info==0
            y=sol.reshape(n,-1)
        else:y=exact
        a=bounded(y@V,d)
        # Native c access without flux. Compare it to flux from the same run.
        z=y@V[:,:2]/q[:2]
        J=(m[0][:,None]*(y[:-1]-y[1:]))@V[:,0]/q[0]
        c=J/(z[:-1,0]-z[1:,0])
        b=combine(c,z)
        rc=norm(c/m[0]-1)/np.sqrt(n-1)
        av=np.concatenate(a).astype('f2').astype(float)
        mat=tuple(np.split(av,[n-1,2*n-1]))
        err=norm(solve(mat,x,31)*g-ref)/norm(ref)
        res.append([seed,d,tol,err,rc,np.array_equal(np.concatenate(b).astype('f2'),np.concatenate(combine(m[0],z)).astype('f2'))])
    return res
if __name__=='__main__':
    with Pool(3) as p: rows=sum(p.map(compare,[(i,d) for i in range(930,954) for d in [1,4,8]]),[])
    a=pd.DataFrame(rows,columns='seed d tol err c_error same_coeff'.split());a['hit']=a.err<.01
    a.to_csv('data/bounded.csv',index=False)
    print(a.groupby(['tol']).agg(hits=('hit','sum'),med=('err','median'),p90=('err',lambda x:x.quantile(.9,interpolation="higher")),c_max=('c_error','max'),equal=('same_coeff','sum')))
    print(a.groupby(['tol','d']).hit.sum())
