"""Additional two-level control with the same background and three vector steps.
Restrict the full residual by commuting the fine-grid curl symbol with modal restriction.
The implementation takes advantage of cancellation of the known background."""
from design import *
import gc
from make import physical
from solve import checks
def cyc(inp,c,n,pos):
    w=data(A,c)
    if pos==0:return field(inp,w,('B',n,1,7,3,.01))
    J,b,tag=inp;S=inflate(tag,w)
    F=spatial.current(N,J,b)
    p=w[0]
    Y=np.zeros_like(F);Y[:2]=plane(J,layer(b,p));I=Y[:2]*p
    # Same first Jacobi update as relax; use exact residual of background
    D=S*Y;D[:2]-=I
    V=-.5*D/(S-4j*N**2/om)
    W=project(Y+V,S,1)
    q=S*W;q[:2]-=I
    # R(K V) via trigonometric transforms at coarse retained modes
    Z=restrict(n,V);z=spatial.transform(Z)
    ks=geom(N)[1][:,:n,:n,:n]
    h=spatial.transform(zcurl(z,ks),True)
    rhs=restrict(n,q)-1j*h/om
    W+=low20(n,rhs,S,.01)
    project(W,S,7)
    relax(W,S,F,2)
    return W,S
def go(i):
    inp=inputs(i);c=context(i);J,b,L=inp
    S=inflate(L,physical(c))
    E,_=spatial.solve_sigma(spatial.current(N,J,b),S,tol=1e-9)
    assert checks(N,J,b,E,S)['res']<1.1e-9
    H=power(E,S)
    out=[]
    for n in [8,10,12]:
        for pos in [0,1]:
            W,U=cyc(inp,c,n,pos)
            out.append([i,n,pos,norm(power(W,U)-H)/norm(H)])
    return out
def bench():
    gc.disable()
    tasks=[(n,pos) for n in (8,10,12) for pos in (0,1)]
    gen=np.random.default_rng(771)
    for i in cases:
        inp=inputs(i);c=context(i)
        for r in range(3):
            gen.shuffle(tasks)
            for n,pos in tasks:
                t=perf_counter_ns();W,U=cyc(inp,c,n,pos);H=power(W,U);ms=(perf_counter_ns()-t)/1e6
                if i!=400 or r>0:yield (i,n,pos,r,ms)
if __name__=='__main__':
    with Pool(4) as pp:out=pp.map(go,cases)
    v=pd.DataFrame(sum(out,[]),columns='i n pos P'.split())
    v.to_csv('cycle.csv',index=False)
    t=pd.DataFrame(bench(),columns='i n pos rep ms'.split())
    t.to_csv('cycletime.csv',index=False)
    print(v.groupby(['n','pos']).P.mean()*100,t.groupby(['n','pos']).ms.median())
