"""Independent extension. Rank groups using TM only. Same counts for all allocations."""
from study21 import *
from time import perf_counter
from scipy.linalg import solve_banded
from scipy import sparse
test_ids=list(range(1200,1456))
def mat(i):return (i-1200)//4
@lru_cache(None)
def system21(tm):
    # precompile the fixed cylindrical FEM-like difference operator (no material information).
    K,f=system(9*N,tm);n=9*N
    p=np.ravel(np.stack([n-1+np.arange(n-1),np.arange(n-1)],axis=1))
    p=np.r_[p,2*n-2] if tm else np.arange(n-1)
    inv=np.argsort(p); bw=2 if tm else 1
    a=-1j*K[np.ix_(p,p)];ab=np.zeros((2*bw+1,len(p)),complex)
    x,y=np.nonzero(a)
    assert abs(x-y).max()<=bw
    ab[bw+x-y,y]=a[x,y]
    return bw,ab,p,inv,f[p]
def capture_fast(w,tm):
    bw,ab,p,inv,f=system21(tm)
    a=ab.copy();a[bw]+=(w if tm else w[:3]).ravel()[1:][p]
    u=solve_banded((bw,bw),a,f,check_finite=False)[inv]
    n=9*N
    return (np.r_[u[2:n-1:3],u[n::3]] if tm else u[2:n-1:3]).astype('c8')

@lru_cache(None)
def stdweights(tm):
    K,f=weights21(tm,4,9);K1,f1=info(tm)
    return (81*K-K1)/80,(81*f-f1)/80
def std(rec,tm):
    K,f=stdweights(tm);x=rec.astype(complex)
    a=((f+1j*(K@x))/x).real
    v=np.empty((6,N));v[:3,1:]=np.r_[0.,a[:3*N-1]].reshape(3,N)[:,1:]
    v[:3,0]=v[:3,1];v[3:]=a[3*N-1:].reshape(3,N) if tm else 2.
    return np.clip(v,1,18)
def recon(rec,name):
    if name in ['std','std2']:
        w=std(rec['tm3'],True)
        if name=='std2':w[:3]=std(rec['te3'],False)[:3]
        return w
    return get(rec,name)
def solution(inp,v,n):return power(*field(inp,v,('B',n,1,7,3,.01)))
def plans(noise):
    p=[('tm4',10),('tm4',12),('both4',10),('both4',12),('std',12),('std2',10),('std2',12),('tm',10),('both',10),('te',10)]
    if noise:return [t for t in p if t[1]==10 or t in [('std',12),('tm4',12)]]
    return p
def item(i,noise):
    rec={k:v[mat(i)] for k,v in book2.items()}
    if noise:
        rng=np.random.default_rng(90351+mat(i))
        for k,z in rec.items():
            h=rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)
            rec[k]=(z+noise*h*norm(z)/norm(h)).astype('c8')
    return rec
def runs(i):
    yield 0.
    if i%4==0:yield from [1e-4,1e-3]
def stampone(i):
    inp=layouts(i);rows=[]
    for noise in runs(i):
        rec=item(i,noise);sc=scores(inp,rec['tm3'])
        for k,n in plans(noise):
            h=solution(inp,recon(rec,k),n)
            rows.append(dict(i=i,c=mat(i),noise=noise,k=k,n=n,stamp=stamp(h),**sc))
    return rows
if __name__=='__main__':
    from make import physical,capture
    if 'cal' in sys.argv:
        bank={k:np.array([capture_fast(physical(500+c,N*3),tm) for c in range(64)]) for tm,k in [(True,'tm3'),(False,'te3')]}
        for k,tm in [('tm3',True),('te3',False)]:
            for c in range(4):
                ref=capture(physical(c+500,N*3),tm,3)
                assert norm(ref-bank[k][c])/norm(ref)<1e-6
        np.savez('bank21.npz',**bank)
    elif 'time' in sys.argv:
        book2=dict(np.load('bank21.npz'));rows=[]
        for j in range(3):
            rng=np.random.default_rng(j+229)
            for i in rng.permutation(test_ids):
                rec=item(i,0.);x=layouts(i);w=physical(500+mat(i),3*N)
                ts=[('tm2d',0),('te2d',0),('score',0),('simple',0),*plans(0.)[:7]]
                rng.shuffle(ts)
                for k,n in ts:
                    t=perf_counter()
                    if k in ('tm2d','te2d'):out=capture_fast(w,k=='tm2d')
                    elif k=='score':out=scores(x,rec['tm3'])
                    elif k=='simple':out=norm(profile(rec['tm3'])[0,1:]/recover21(rec['tm3'])[0,1:]-1)
                    else:out=solution(x,recon(rec,k),n)
                    rows.append([i,j,k,n,1e3*(perf_counter()-t)])
        pd.DataFrame(rows[len(ts)*3:],columns=['i','r','k','n','ms']).to_csv('choice_time21.csv',index=False)
    else:
        book2=dict(np.load('bank21.npz'))
        with Pool(5) as pp:z=pd.DataFrame(sum(pp.map(stampone,test_ids),[]))
        z.to_csv('choice_pre21.csv',index=False)
        t=z[z.noise==0].groupby('c')[['score','at','unweighted','q','rho']].mean()
        plans0=pd.DataFrame({k:t[k].rank(ascending=False,method='first')<=16 for k in t})
        plans0.to_csv('route21.csv')
        freeze('choices21.sha','choices21.py choice_protocol21.md bank21.npz choice_pre21.csv route21.csv pre21.sha'.split())
