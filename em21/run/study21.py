"""No 3-D answers here. All pre-scoring decisions are made with one TM record.
The full comparison arms are generated separately; no costs shared on the clock."""
from observe21 import *
import sys

def layouts(i):
    family=(i-800)//96
    J,b,L=layout(i)
    if family:
        # New part templates, same chamber. Independently vary height & angle.
        g=np.random.default_rng(37881+i)
        b=int(g.integers(4,20)); c,s=np.cos(t:=g.uniform(-np.pi,np.pi)),np.sin(t)
        a,d,e=g.uniform(.35,.65,size=3)
        for j in range(3):
            X,Y,Z=np.ogrid[0:N,0:N,0:N]
            x=(X+.5*(j==0))/N-a;y=(Y+.5*(j==1))/N-d;z=(Z+.5*(j==2))/N-e
            u=c*x+s*y;v=c*y-s*x
            if (i//4)%2:
                part=((u/.23)**2+(v/.32)**2+((z-.4*u)/.26)**2<1)&(v<.05)
                sec=(abs(u-.4*z)<.17)&(abs(v-.14)<.07)&(abs(z)<.27)
            else:
                part=(abs(u)<.26)&(abs(v)<.27)&(abs(v)>.09)&(abs(z+.6*v)<.14)
                sec=(abs(u+.1)<.13)&(abs(v)<.05)&(abs(z)<.32)
            L[j]=np.where(part,1,np.where(sec,2,0))+3*(j==2)
    return J,b,index(L)

def group(i):return (i-800)//4
ids=range(800,992)
def get(rec,method):
    if method=='te':return profile(rec['te3'],False)
    if method=='tm':return profile(rec['tm3'])
    if method=='both':
        v=profile(rec['te3'],False);v[3:]=profile(rec['tm3'])[3:];return v
    if method=='te4':return recover21(rec['te3'],False)
    v=recover21(rec['tm3'])
    if method=='both4':v[:3]=recover21(rec['te3'],False)[:3]
    if method=='std4':
        # continuum finite differences rather than known fine-step stencil
        K,f=weights21(True,4,9)
        x=rec['tm3'].astype(complex)
        K1,f1=info(True)
        k=(81*K-K1)/80;g=(81*f-f1)/80
        w=((g+1j*(k@x))/x).real
        v[:3,1:]=np.r_[0.,w[:3*N-1]].reshape(3,N)[:,1:];v[:3,0]=v[:3,1]
        v[3:]=w[3*N-1:].reshape(3,N)
        v=v.clip(1,18)
    if method=='prior':v[3:]=2.5
    return v

def scores(inp,xtm):
    J,b,tags=inp
    w=recover21(xtm);p=w[0];S=inflate(tags,w)
    Y=plane(J,layer(b,p))
    tm=profile(xtm)
    err=abs(tm[0,1:]/p[1:]-1)
    U=np.broadcast_to(p,S.shape)
    base=power(Y,U)
    q=norm(power(Y,inflate(tags,tm)-S))/norm(base)
    rho=norm((S[:2]-p)*Y/np.sqrt(S[:2]))/norm(np.sqrt(p)*Y)
    return dict(rho=rho,q=q,score=q/rho,at=err[b-1],unweighted=norm(err)/np.sqrt(N-1),
           b=b,rankobs='te' if q>.02*rho else 'tm',grid=8 if rho<.7 else 12)

def adaptive(inp,rec):
    J,b,tags=inp
    w=recover21(rec['tm3']);p=w[0];S=inflate(tags,w)
    Y=np.zeros_like(S,dtype=complex);Y[:2]=plane(J,layer(b,p))
    rho=norm((S[:2]-p)*Y[:2]/np.sqrt(S[:2]))/norm(np.sqrt(p)*Y[:2])
    n=8 if rho<.7 else 12
    h=p*Y[:2]
    project(Y,S,1)
    F=S*Y;F[:2]-=h
    W=low20(n,restrict(n,F),S,.01)
    W+=Y;project(W,S,7)
    relax(W,S,spatial.current(N,J,b),3)
    return power(W,S)

arms=['te','tm','both','prior','te4','tm4','both4','std4']
compare=[(k,10) for k in arms]+[(k,n) for n in [8,12,14] for k in ['tm4','both','both4']]+[('adapt',0),('V4',10)]
def run(inp,rec,k,n):
    if k=='adapt':return adaptive(inp,rec)
    w=get(rec,k)
    return power(*field(inp,w,('V' if k=='V4' else 'B',n,1,7,3,.01)))
def row21(i):
    inp=layouts(i);rec={k:a[group(i)] for k,a in book.items()}
    sc=scores(inp,rec['tm3'])
    r=dict(i=i,group=group(i),family=int(i>=896),**sc)
    for k,n in compare:r[k+str(n)]=stamp(run(inp,rec,k,n))
    assert r['adapt0']==r['tm4'+str(sc['grid'])]
    return r
def bench():
    import gc
    gc.disable()
    tasks=[(k,n) for k,n in compare if k not in ('prior','std4','te4')]
    rng=np.random.default_rng(1209)
    rows=[]
    for i in [800,801,*rng.permutation(list(ids))]:
        inp=layouts(i);rec={k:a[group(i)] for k,a in book.items()}
        for rep in range(4):
            rng.shuffle(tasks)
            for k,n in tasks:
                s=perf_counter_ns();y=run(inp,rec,k,n)
                rows.append((i,k,n,rep,(perf_counter_ns()-s)/1e6))
    df=pd.DataFrame(rows[8*len(tasks):],columns='i obs n rep ms'.split())
    df.to_csv('bench21.csv',index=False)
    print(df.groupby(['obs','n']).ms.agg(['mean','median']))
if __name__=='__main__':
    book=dict(np.load('inputs21.npz'))
    if 'bench' in sys.argv:bench()
    else:
        with Pool(3) as pool: d=pd.DataFrame(pool.map(row21,ids))
        d.to_csv('pre21.csv',index=False)
        freeze('pre21.sha','pre21.csv inputs21.npz make21.py study21.py observe21.py protocol21.md predict20.py records.py make.py model.py spatial.py observation.py forward.py vector.cpp smooth.cpp relaxer.py charge.cpp slab.cpp'.split())
        print(d.groupby('family').agg({'rho':'median','score':'median','grid':'mean'}))
