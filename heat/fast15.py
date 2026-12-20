"""Algebraically equivalent kernels for comparing v14 inference budgets."""
from compare15 import *
from hold14 import unwhole
from scipy.linalg import solve_banded
from study import curve_grid

def layers(m,a,b):
    # Evaluate exact layer impedances at the same 64 modes, joined as a block
    # diagonal tridiagonal system and solved by compiled LAPACK in one call.
    n=len(m)
    r=m[:-1]-m[1:]
    x=np.sqrt(q64[:,None]*(r*a))
    x[x==0]=1.e-15
    d=(x/r)/np.tanh(x)
    o=-(x/r)/np.sinh(x)
    band=np.zeros((3,len(q64),n))
    band[1,:,:-1]=d
    band[1,:,1:]+=d
    band[1,:,-1]+=1/m[-1]
    band[0,:,1:]=o
    band[2,:,:-1]=o
    rhs=np.zeros((len(q64),n))
    rhs[:,b]=1.
    return solve_banded((1,1),band.reshape(3,-1),rhs.ravel(),overwrite_ab=True,
                        overwrite_b=True,check_finite=False).reshape(-1,n).T

# Fixed index arrays do not need to be repeatedly computed at each depth.
knots=[curve_grid(j) for j in (16,16,12,12,8,8,8)]
def krr_fast(buf,b):
    x=np.frombuffer(buf,'<f2').astype(float)
    m=x[:48];T=np.empty((48,8));T[:,0]=m;start=48
    for j,idx in enumerate(knots,1):
        T[:,j]=np.interp(-m,-m[idx],x[start:start+len(idx)])
        start+=len(idx)
    v=T/m[:,None]
    for j in np.flatnonzero(np.any(v[1:]>v[:-1],axis=0)):
        v[:,j]=isotonic_regression(v[:,j],increasing=False).x
    u=np.clip(v,1.e-4,1.)*m[:,None]
    h=np.empty_like(u)
    h[0]=1/u[0]
    h[1:]=h[0]+np.cumsum((m[:-1]-m[1:])[:,None]/(u[:-1]*u[1:]),axis=0)
    h[b+1:]=h[b]
    return compile_op((u*u[b]*h)@W8)
def fast(name,payload,b):
    if name=='fit47':return compile_op(layers(*unwhole(payload),b))
    if name=='known':
        s=len(payload[1])//47
        return compile_op(layers(*payload,s*b)[::s])
    if name=='KRR256':return krr_fast(payload,b)
    raise KeyError(name)

def main():
    rng=np.random.default_rng(71931)
    W=weights(cfg,None)
    data=[inputs(key,t)[1] for key in keysother() for t in tasks]
    heat=source_fields();table=[];checks=[]
    methods=['known','fit47','KRR256']
    for i,p in enumerate(data):
        for b in bl:
            for key in methods:
                op=fast(key,p[key],b);ref=prepare(key,p[key],b)
                for j,h in enumerate(heat):
                    a=evaluate(op,h,W);v=evaluate(ref,h,W)
                    checks.append([i//2,tasks[i%2],b,j,key,norm(v-a)/norm(v)])
    checks=pd.DataFrame(checks,columns='key_index task b type method rel'.split())
    checks.to_csv(HERE/'kernel_checks.csv',index=False)
    print('Worst relative difference vs. original:', checks.groupby('method').rel.max())
    assert checks.rel.max()<1.e-11
    for i in range(-40,480):
        p=data[i%40];b=bl[i%3];h=heat[(i//40)%2]
        for key in rng.permutation(methods):
            t=ns();op=fast(key,p[key],b);t2=ns()
            a=evaluate(op,h,W);t3=ns()
            if i>=0:table.append([i,tasks[i%2],key,(t2-t)/1000,(t3-t2)/1000,(t3-t)/1000])
    d=pd.DataFrame(table,columns='rep task method prepare warm predict'.split())
    d.to_csv(HERE/'fast_timing.csv',index=False)
    print(d.groupby(['task','method']).median().round(2))
if __name__=='__main__':main()
