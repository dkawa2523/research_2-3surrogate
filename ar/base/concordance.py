"""Same-functional checks for main effects and broad curvature diagnostic."""
from curvature import *
def concord():
    z=np.array(list(product([-1.,1.],repeat=4)))
    raw_local={k:np.load(d/f'{k}.npz') for k in ('D','flip','star')}
    def corner(t):
        u=raw_local['D' if t.prod()==-t[0] else 'flip']
        ix=np.argmin(np.linalg.norm(z4(u['pts'])-t,axis=1))
        assert np.allclose(z4(u['pts'])[ix],t)
        return u['X'][ix]
    X=np.stack([corner(t) for t in z])
    g=prior_g()
    rows=[]
    for label,func in [('mean(log n)',avglog),('log(mean n)',avg)]:
        Y=func(X);r=func(raw_local['star']['X']);q=(r[1:5]+r[5:])/2-r[0]
        slope=z.T@Y/16;A=np.diag(q)
        for i,j in combinations(range(4),2):
            A[i,j]=A[j,i]=(z[:,i]*z[:,j])@Y/32
        eigen,V=np.linalg.eigh(A);k=abs(eigen).argmax()
        rows.append([label,slope@g/np.linalg.norm(slope),abs(g@V[:,k]),abs(V[3,k]),eigen[k]])
    result=pd.DataFrame(rows,columns='func slope_cos curvature_abs_cos abs_wall eigen'.split())
    print(result);result.to_csv('../scores/alignment.csv',index=False)
if __name__=='__main__':concord()

def current_interaction():
    c=[]
    for k in ('D','flip'):
        a=np.load(d/(k+'.npz'));z=z4(a['pts']);Y=a['X'].reshape(9,-1);co=a['co']
        t=z[:4,1:]
        assert np.allclose(z[5:,1:],t) and np.allclose(z[5:,0],1.) and np.allclose(z[:4,0],-1.)
        R=np.c_[np.ones(4),t]
        assert np.allclose(R.T@R,4*np.eye(4))
        H=R.T@(Y[5:]-Y[:4])/8
        assert np.max(abs(H-np.vstack([co[1],np.sqrt(2)*co[9:12]])))<1.e-12
        c.append(H)
    v=pd.read_csv('../scores/effects.csv')
    for i,j in enumerate(['IH','Ip','Ia']):
        y=v[v.pair==j].iloc[0]
        cn=np.array([avglog(b)[1+i] for b in c])
        assert np.isclose(cn.mean(),y.linear_true)
        print('D, flip, mean of log state estimates, gap/2',j,cn,cn.mean(),np.ptp(cn)/2)
if __name__=='__main__':current_interaction()
