"""Whole-batch deployment timings; generate only selected calibrations, reuse host fields.
Compilation, geometry, hidden profile generator, common 2-D stencil setup outside timer."""
from choices21 import *
from make import physical
import gc

def build_u(inp,w):
    J,b,tags=inp;p=w[0];S=inflate(tags,w)
    Y=plane(J,layer(b,p))
    return Y,S
def finish(inp,w,n,Y,S):
    J,b,_=inp
    X=np.zeros_like(S,dtype=complex);X[:2]=Y;bg=w[0]*Y
    project(X,S,1);F=S*X;F[:2]-=bg
    W=low20(n,restrict(n,F),S,.01)
    W+=X;project(W,S,7);relax(W,S,spatial.current(N,J,b),3)
    return power(W,S)
def batch(method,inputs,cal):
    wt={c:recover21(cal(c,True)) for c in range(64)} if method not in ['score','at'] else {}
    ys={};priority=np.zeros(64)
    if method in ['score','at']:
        for c in range(64):
            x=cal(c,True);u=profile(x);w=wt[c]=recover21(x)
            for i in range(1200+c*4,1204+c*4):
                inp=inputs[i];b=inp[1]
                if method=='at':priority[c]+=abs(u[0,b]/w[0,b]-1)
                else:
                    Y,S=ys[i]=build_u(inp,w);p=w[0]
                    U=np.broadcast_to(p,S.shape)
                    q=norm(power(Y,inflate(inp[2],u)-S))/norm(power(Y,U))
                    rho=norm((S[:2]-p)*Y/np.sqrt(S[:2]))/norm(np.sqrt(p)*Y)
                    priority[c]+=q/rho
        add=np.argsort(-priority,kind='stable')[:16]
    elif method=='random':add=np.random.default_rng(97).permutation(64)[:16]
    elif method.startswith('both'):add=np.arange(64)
    else:add=[]
    flag=np.zeros(64,bool);flag[add]=True
    for c in add:wt[c][:3]=recover21(cal(c,False),False)[:3]
    out=[]
    for i,inp in inputs.items():
        c=mat(i);w=wt[c]
        n=10 if (method=='tm10' or (flag[c] and method!='both12')) else 12
        y,s=ys[i] if method=='score' and not flag[c] else build_u(inp,w)
        out.append(finish(inp,w,n,y,s))
    return flag,out
if __name__=='__main__':
    check('choices21.sha');check('pre21.sha')
    gc.disable()
    inputs={i:layouts(i) for i in test_ids};mat2=[physical(c+500,N*3) for c in range(64)]
    def channel(c,tm):return capture_fast(mat2[c],tm)
    sig=pd.read_csv('choice_pre21.csv').query('noise==0').set_index(['i','k','n']).stamp.to_dict()
    plans0=pd.read_csv('route21.csv',index_col='c')
    strategies=['tm10','both10','tm12','both12','score','at','random']
    z=[];rng=np.random.default_rng(359)
    for rep in range(-1,5):
        rng.shuffle(strategies)
        for k in strategies:
            start=perf_counter();flag,out=batch(k,inputs,channel)
            dt=(perf_counter()-start)*1e3/256
            if k in plans0:assert np.array_equal(flag,plans0[k].to_numpy())
            if rep<0:
                for i,y in zip(test_ids,out):
                    b=flag[mat(i)]
                    n=10 if (k=='tm10' or (b and k!='both12')) else 12
                    assert stamp(y)==sig[(i,'both4' if b else 'tm4',n)]
            else:z.append((k,rep,dt))
            del out
    t=pd.DataFrame(z,columns=['rule','rep','ms'])
    t.to_csv('e2e21.csv',index=False)
    print(t.groupby('rule').ms.agg(['min','median','max']))
