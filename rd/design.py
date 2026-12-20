from model import *
from scipy.optimize import linprog
def ranges(d):
    r=np.r_[np.full(n-1,n),np.full(n,d*d/n),np.full(n,1./n)]
    return r*.35,r*2.25
def combine(c,u):
    ratios=u[1:,:2]/u[:-1,:2]
    h=np.zeros((len(c)+1,2));h[0]=1/u[0,:2]
    h[1:]+=c[:,None]*(1/ratios-1);h[:-1]+=c[:,None]*(ratios-1)
    return c.copy(),h[:,0].copy(),(h[:,1]-h[:,0])/mu
def box(u,d):
    # This function sees just two measured columns and public bounds.
    low,high=ranges(d);s=n-1
    def phi(c):return np.concatenate(combine(c,u))[s:]
    y=phi(np.zeros(s))
    X=np.array([phi(e)-y for e in np.eye(s)]).T
    out=[]
    for sign in [1,-1]:
        result=linprog(np.ones(s)*sign,A_ub=np.vstack([X,-X]),b_ub=np.r_[high[s:]-y,y-low[s:]],bounds=list(zip(low[:s],high[:s])),method='highs',options={'primal_feasibility_tolerance':1.e-9})
        assert result.success
        mat=combine(result.x,u)
        x=np.concatenate(mat)
        assert min(x-low)>-1.e-7 and min(high-x)>-1.e-7
        assert norm(solve(mat,L[:2])-u[:,:2])/norm(u[:,:2])<1.e-9
        out.append(mat)
    assert np.all(out[0][0]<=out[1][0]+1e-8)
    return out
def curves(mat,b,lo,hi,u):
    c=mat[0]
    big=column(lo[0],u[:,0],b);small=column(hi[0],u[:,0],b)
    assert np.min(big-small)>-1e-9
    return contrast(big,small),(big[b]-small[b])/(big[b]+small[b]),norm(big-small)/2,((big-small)/(big+small)).max()
def triplet(u,lam=L[:3]):
    # Direct recursion of curvature ratios, only for noiseless checks
    def sec(x):return x[...,2]-x[...,0]-(x[...,1]-x[...,0])*(lam[2]-lam[0])/(lam[1]-lam[0])
    r=u[1:,:3]/u[:-1,:3]
    c=np.empty(len(r));c[0]=-sec(1/u[0,:3])/sec(r[0])
    for i in range(1,len(c)):c[i]=-c[i-1]*sec(1/r[i-1])/sec(r[i])
    return combine(c,u)
epslist=[1.e-8,1.e-6,1.e-4,1.e-3]
seeds=list(range(900,924))
def sample(key):
    seed,d=key;mat=props(seed,d);u=solve(mat);v=field(u)
    lo,hi=box(u[:,:2],d)
    r=[];pairs=[];detail=[];coords=[];pred=[]
    triple=triplet(u)
    ir=norm(np.concatenate(triple)/np.concatenate(mat)-1)/np.sqrt(3*n-1)
    Q=np.concatenate(mat)
    low,high=ranges(d)
    for b in [0,n//2,n-1]:
        r.append([seed,d,b,*curves(mat,b,lo,hi,u),ir])
    def add(label,eps,b,i,t,pair,lower):
        mat0,mat1=pair
        u0=solve(mat0);u1=solve(mat1)
        x=fullgap(u0,u1)
        two=norm(u0[:,:2]-u1[:,:2])/norm(u0[:,:2])
        assert two<1.e-10
        if label=='all':assert x<=eps
        if label.startswith('float'):assert np.array_equal(field(u0).astype(label),field(u1).astype(label))
        for z in pair:
            w=np.concatenate(z);assert min(w-low)>-1.e-7 and min(high-w)>-1.e-7
        bound=contrast(column(mat0[0],u0[:,0],b),column(mat1[0],u1[:,0],b))
        assert abs(lower-bound)<1.e-9
        pairs.append(np.stack([np.concatenate(z) for z in pair]))
        detail.append([seed,d,label,eps,b,i,t,x,two,lower])
    for b in [0,n//2,n-1]:
        add('two',0,b,-1,0,[lo,hi],curves(mat,b,lo,hi,u)[0])
    for eps in epslist:
        p=candidates(mat,eps)
        for b in [n//2,n-1]:
            i,t,g=choose(mat,u,p,b)
            add('all',eps,b,i,t,[mat,make_pair(mat,i,t,u)],g)
    # Exact agreement in round-to-nearest floating-point cells, not a Gaussian model.
    for typ in ['float16','float32']:
        lim=candidates(mat,None)
        top=lim.copy();bot=top*0.
        # exact formula for all columns of the perturbed temperature
        z,_,den=sensitivities(mat,u)
        base=v.astype(typ)
        p=np.zeros_like(lim)
        for i in range(n-1):
            h=solve(mat,L,i)
            D=den[i]*u[i]/h[i]
            for step in range(24):
                t=(bot[i]+top[i])/2
                alt=u-h*(D*t/(1+t*den[i]))
                if np.array_equal(field(alt).astype(typ),base):bot[i]=t
                else:top[i]=t
            p[i]=bot[i]*.995
            while p[i]>0 and not np.array_equal(field(solve(make_pair(mat,i,p[i],u))).astype(typ),base):
                p[i]*=.5
        for b in [n//2,n-1]:
            i,t,g=choose(mat,u,p,b)
            add(typ,0,b,i,t,[mat,make_pair(mat,i,t,u)],g)
    return r,detail,pairs
def main():
    Path('data').mkdir(exist_ok=True)
    d1=[];d2=[];pairs=[]
    with Pool(4) as pool:
        for j,(r,d,b) in enumerate(pool.imap(sample,[(s,d) for d in [1,4,8] for s in seeds])):
            d1+=r;d2+=d;pairs+=b
            if j%12==0:print(j,flush=True)
    a=pd.DataFrame(d1,columns='seed d depth lb peak radius upper inv_error'.split())
    a.to_csv('data/box.csv',index=False)
    b=pd.DataFrame(d2,columns='seed d kind eps depth cut p actual two predicted'.split())
    b.index.name='pair';b.to_csv('data/pre.csv')
    np.save('data/pairs.npy',np.array(pairs))
    with open('data/seal.txt','w') as f:
        for name in ['model.py','design.py','plan.txt','data/box.csv','data/pre.csv','data/pairs.npy']:
            print(hashlib.sha256(Path(name).read_bytes()).hexdigest(),name,file=f)
    print(a.groupby(['d','depth']).median().round(6).to_string())
    print(b.groupby(['kind','eps','d','depth']).predicted.median().unstack().mul(100).to_string())
if __name__=='__main__':main()
