from unknown import *
from make import physical
from solve import checks
def check_order(i):
    inp,c,side=setup(i)
    J,b,tag=inp;F=spatial.current(N,J,b)
    w=physical(c+28);r=reverse(w)
    base=inflate(tag,(w+r)*.5)
    diff=inflate(tag,(w-r)*.5)
    def pm(S):
        E,_=spatial.solve_sigma(F,S,tol=1.e-10)
        assert checks(N,J,b,E,S)['res']<1.1e-10
        return power(E,S).ravel()
    Y=pm(base)
    out=[]
    for eta in (1.,.5,.25,.125,.0625):
        y=[]
        for bits in itertools.product([0,1],repeat=3):
            invert=np.logical_xor(side,np.array(bits)[tag//N%3])
            y.append(pm(base+eta*np.where(invert,-diff,diff)))
        u=np.stack(y)
        n=norm(u,axis=1)
        w0=n**-2
        center=(w0@u)/w0.sum()
        floor=np.mean((norm(u-center,axis=1)/n)**2)**.5
        e=norm(center-Y)*np.sqrt(np.mean(w0))
        out.append([i,eta,floor,e,e**2])
    return out
if __name__=='__main__':
    with Pool(4) as pool:out=pool.map(check_order,range(600,664,8))
    df=pd.DataFrame(sum(out,[]),columns='i eta floor excess regret'.split())
    df.to_csv('order.csv',index=False)
    v=df.groupby('eta')[['floor','excess','regret']].mean()
    print(v);print(np.log2(v.iloc[1]/v.iloc[0]))
