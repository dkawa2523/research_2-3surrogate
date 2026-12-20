"""Ex-post verification only. Conservative deterministic accuracy balls, not a statistical error model."""
from score import *
from scipy import sparse as sp
from scipy.sparse.linalg import cg, spsolve
def joint(mat,T):
    c,k,a=mat
    B=sp.diags([-c,k+np.r_[0,c]+np.r_[c,0],-c],[-1,0,1])
    return (sp.kron(B,sp.eye(T.shape[0]))+sp.kron(sp.diags(a),T)).tocsr()
def rhs(f,b):
    x=np.zeros((n,len(f)));x[b]=f
    return x.ravel()
def archive():
    j=np.arange(1,nr);r=(np.arange(nr)+.5)/nr
    off=-nr*j/np.sqrt(r[1:]*r[:-1])
    T=sp.diags([off,nr*(np.r_[j,0]+np.r_[0,j])/r,off],[-1,0,1])
    f=rhs(s*(.05+(r>.65)),0)
    out=[]
    for d in [1,4,8]:
        for seed in range(900,924):
            mat=props(seed,d);u=solve(mat);M=joint(mat,T)
            x=((u*q)@V.T).ravel()
            g=column(mat[0],u[:,0],n-1)
            for tol in [1.e-3,1.e-5,1.e-7]:
                y,info=cg(M,f,rtol=tol,atol=0.)
                assert info==0
                res=norm(M@y-f)/norm(f)
                err=norm(x-y)/norm(y)
                # Set the smallest decimal accuracy ball containing the computed central profile
                eps=10.**np.ceil(np.log10(err))
                slack=(eps-err)*norm(y)/norm(x)
                p=candidates(mat,slack)
                i,t,lb=choose(mat,u,p,n-1)
                alt=make_pair(mat,i,t,u)
                assert np.max(abs(np.concatenate(alt)/np.concatenate(mat)-1))<=.3000000001
                up=solve(alt);h=column(alt[0],up[:,0],n-1)
                gap=norm(((up*q)@V.T).ravel()-y)/norm(y)
                assert gap<=eps+1.e-12 and err<=eps+1.e-12
                assert abs(contrast(g,h)-lb)<1.e-10
                out.append([seed,d,tol,res,err,eps,gap,i,t,lb])
    t=pd.DataFrame(out,columns='seed d tol residual actual radius other cut p lb'.split())
    t.to_csv('data/cg.csv',index=False)
    print(t.groupby(['d','tol'])[['residual','actual','radius','other','lb']].median().to_string())
    print(t.groupby(['d','tol']).lb.apply(lambda a:sum(a>.01)))
def direct():
    # Independent, physical-space sparse reference, with non-rectangular section
    a,b=24,18
    x,y=np.meshgrid((np.arange(a)+.5)/a,(np.arange(b)+.5)/b,indexing='ij')
    keep=((x-.56)**2+(y-.43)**2>.18**2)&~((x<.27)&(y>.65))
    ind=np.flatnonzero(keep)
    def lap(m,h):
        E=sp.diags([-np.ones(m-1),np.ones(m-1)],[0,1],shape=(m-1,m))/h
        return E.T@E
    T=(sp.kron(lap(a,2.05/a),sp.eye(b))+sp.kron(sp.eye(a),lap(b,1.3/b))).tocsr()[ind][:,ind]
    T=T-sp.diags(T@np.ones(len(ind)))
    q2=rhs((.01+np.exp(-55*(x-.81)**2-45*(y-.6)**2))[keep],31)
    pp=np.load('data/pairs.npy')
    z=pd.read_csv('data/output.csv.gz').query('d==8 and seed==900 and depth==31 and target=="mask" and (kind=="two" or eps==1.e-6)')
    tab=[]
    for row in z.itertuples():
        X,Y=[spsolve(joint(unpack(v),T),q2) for v in pp[row.pair]]
        dif=abs(contrast(X,Y)-row.verified)
        tab.append([row.pair,len(X),contrast(X,Y),row.verified,dif])
        assert dif<1.e-10
    pd.DataFrame(tab,columns='pair dof sparse modal abs_gap'.split()).to_csv('data/direct.csv',index=False)
    print(tab)
if __name__=='__main__':
    check();archive();direct()
