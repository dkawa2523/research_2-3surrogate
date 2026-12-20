"""No artificial additive noise. Native axisymmetric finite volumes and linear FEM."""
from heat import np,cyl,direct,norm
from study import material_case
from scipy.sparse import diags,eye,kron
from functools import lru_cache
from multiprocessing import Pool
import pandas as pd
from pathlib import Path
depths=np.arange(2,47,4)
def media(section):
    start=14200 if section=='nodal' else 15200
    return [(section,family,seed) for fm,family in enumerate(['irreg','unseen']) for seed in range(start+100*fm,start+100*fm+20)]
def mat14(section,family,seed):
    if section=='nodal':return material_case(seed,family)
    # N=48 vertical observation nodes, 47 layers with coincident or independent interfaces.
    rg=np.random.default_rng(seed)
    def cuts():return np.sort(rg.choice(np.arange(1,47),8,replace=False))
    a,b=cuts(),cuts()
    def bands(cuts):
        return np.exp(rg.uniform(-1.,1.,9))[np.searchsorted(cuts,np.arange(47),side='right')]*.2/47
    R=bands(a);A=bands(a if family=='irreg' else b)
    return np.cumsum(np.r_[R,rg.uniform(.035,.17)][::-1])[::-1],A
def load(n):
    # area integral at fixed radius 31/48; exactly identical to old load on n=96.
    r=np.arange(n+1,dtype=float)/n
    return .05+np.diff(np.maximum(r*r-(31/48)**2,0))/np.diff(r*r)
def fe(m,a,lam,b=0,refine=1,scheme='fe'):
    # dynamic stiffness per interval. exact is analytic continuum in z.
    nr=len(m);R=(m[:-1]-m[1:])/refine
    R=np.repeat(R,refine);a=np.repeat(a/refine,refine)
    y=a[:,None]*lam.ravel();u=(1/R)[:,None]
    if scheme=='exact':
        arg=np.sqrt(y*R[:,None]);arg[arg==0]=1.e-15
        diag=u*(arg/np.tanh(arg));sub=-u*(arg/np.sinh(arg))
    else:
        diag=u+y/3;sub=-u+y/6
    D=np.zeros((len(R)+1,y.shape[1]))
    D[:-1]+=diag;D[1:]+=diag;D[-1]+=1/m[-1]
    f=np.zeros_like(D);f[b*refine]=1
    for i in range(1,len(f)):
        v=sub[i-1]/D[i-1];D[i]-=sub[i-1]*v
        if i>b*refine:f[i]-=v*f[i-1]
    f[-1]/=D[-1]
    for i in range(len(f)-2,-1,-1):
        f[i]=(f[i]-sub[i]*f[i+1])/D[i]
    return f[::refine]
def solve2(mat,n,model='nodal',refine=1):
    r,la,v,s=cyl(n)
    z=direct(*mat,la) if model=='nodal' else fe(*mat,la,refine=refine,scheme=model)
    return ((z*((s*load(n))@v))@v.T)/s
@lru_cache(None)
def radial(n):
    r,la,v,s=cyl(n);k=np.arange(1,n,dtype=float)
    d=n*(np.r_[0,k]+np.r_[k,0])/r
    a=-n*k/np.sqrt(r[:-1]*r[1:])
    return diags((a,d,a),(-1,0,1),format='csr')
def csr(mat,n):
    m,a=mat;c=1./(m-np.r_[m[1:],0.])
    k=diags((-c[:-1],c+np.r_[0,c[:-1]],-c[:-1]),[-1,0,1])
    if len(a)==len(m):A=diags(a)
    else:A=diags([a/6,(np.r_[a,0]+np.r_[0,a])/3,a/6],[-1,0,1])
    return (kron(k,eye(n),format='csr')+kron(A,radial(n),format='csr')).tocsr()
def cg_snapshots(mat,n=96):
    # preconditioned CG in area-scaled coordinates. check actual residual after crossing.
    s=cyl(n)[3]
    K=csr(mat,n)
    f=np.zeros(K.shape[0]);f[:n]=s*load(n)
    inv=1/K.diagonal();x=f*0;r=f.copy();p=inv*r;d=r@p
    thresholds=iter([1.e-2,1.e-3,1.e-4,1.e-6,1.e-10]);tau=next(thresholds)
    for it in range(1,5000):
        v=K@p;alpha=d/(p@v)
        x+=alpha*p;r-=alpha*v
        if norm(r)<tau*norm(f):
            yield f'cg{int(-np.log10(tau))}',x.reshape((-1,n))/s,it,norm(f-K@x)/norm(f)
            tau=next(thresholds,None)
            if tau is None:return
        z=inv*r;dp=r@z;p=z+(dp/d)*p;d=dp
    raise ValueError('CG did not converge')
def reduce_area(Y,n):
    N=Y.shape[1];assert N%n==0
    return (Y*cyl(N)[3]**2).reshape(len(Y),n,-1).sum(2)/cyl(n)[3]**2
@lru_cache(None)
def to96(n):
    if n>=96:
        if n==96:return np.eye(96)
        return reduce_area(np.eye(n),96)
    r=cyl(n)[0];t=cyl(96)[0]
    return np.stack([np.interp(t,r,x) for x in np.eye(n)])
def err(y,z):
    s=cyl(y.shape[1])[-1]
    return norm((y-z)*s)/norm(z*s)
def unit(key):
    section,family,seed=key;mat=mat14(*key)
    solver='nodal' if section=='nodal' else 'exact'
    fine=solve2(mat,768,solver);fine96=reduce_area(fine,96)
    v=solve2(mat,96,solver)
    data=[]
    def save(k,Y,it=0,resid=0.):
        n=Y.shape[1];y=Y@to96(n)
        row=[*key,k,n,it,resid,err(y,fine96),err(Y,reduce_area(fine,n)),err(y,v)]
        data.append((row,Y))
    for k,y,it,rr in cg_snapshots(mat):save(k,y,it,rr)
    if section=='nodal':
        for n in (24,48,96,192,384):save('r'+str(n),solve2(mat,n))
    else:
        for n,refine in [(24,1),(48,1),(96,1),(96,2),(96,4),(192,4),(384,8)]:
            save(f'r{n}z{refine}',solve2(mat,n,'fe',refine))
        save('exact96',v)
    return data
def main():
    out=[];rows=[]
    cyl(768)
    with Pool(4) as pool:
        for items in pool.imap(unit,media('nodal')+media('layer')):
            for row,Y in items:
                rows.append([len(rows)]+row);out.append(Y.ravel())
    d=pd.DataFrame(rows,columns='idx section family seed mode n its relres diff96 diffnative samegrid'.split())
    out=np.concatenate(out)
    np.save('data/raw.npy',out);d.to_csv('data/keys.csv',index=False)
    print(d.groupby(['section','mode'])[['its','relres','diff96','diffnative','samegrid']].median().to_string(),flush=True)
if __name__=='__main__':main()
