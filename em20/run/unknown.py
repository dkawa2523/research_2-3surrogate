"""New 3D material patterns in which each material has independent lateral orientation."""
from design import *
import itertools,sys
jobs=range(600,664)
G={'forward':fast,'mean6':fast,'even':fast,'even_X12':('X',12,0,8,3,.01),'even_V':('V',10,1,7,3,.01),
    'even_M14':('M',14,0,8,0,.01),'even_B0':primary, 'even_X10':('X',10,0,8,3,.01)}
def prepare():
    from make import capture,physical
    np.savez('fresh.npz',**{key:np.array([capture(physical(c,3*N),tm,3) for c in range(28,44)]) for key,tm in [('te3',False),('tm3',True)]})
def setup(i):
    inp=inputs(i)
    c=(i-600)//4
    J,b,tag=inp
    # Which subpart: known plane with a different normal for each material
    rng=np.random.default_rng(51219+i)
    angle=rng.uniform(0,2*np.pi,3)
    side=np.empty_like(tag,bool)
    for j in range(3):
        t=tag[j]//N%3
        x=(np.arange(N)+.5*(j==0))/N-.5
        y=(np.arange(N)+.5*(j==1))/N-.5
        side[j]=np.cos(angle)[t]*x[:,None,None]+np.sin(angle)[t]*y[None,:,None]>0
    return inp,c,side
def apply(A,inp,c,k):
    w=data(A,c)
    if k=='mean6':w=np.repeat(means(w)[:,None],N,axis=1)
    if k.startswith('even'):w=(w+reverse(w))*.5
    E,S=field(inp,w,G[k])
    return power(E,S)
def freeze_one(i):
    inp,c,_=setup(i)
    return [(i,k,stamp(apply(A2,inp,c,k))) for k in G]
def reference(i):
    from make import physical
    from solve import checks
    inp,c,side=setup(i)
    J,b,tag=inp;F=spatial.current(N,J,b)
    w=physical(c+28);sr=inflate(tag,reverse(w));sp=inflate(tag,w)
    v=[];maxres=0
    for bits in itertools.product([0,1],repeat=3):
        invert=np.logical_xor(side,np.array(bits)[tag//N%3])
        S=np.where(invert,sr,sp)
        E,k=spatial.solve_sigma(F,S,tol=1e-9)
        maxres=max(maxres,checks(N,J,b,E,S)['res'])
        v.append(power(E,S))
    assert maxres<1.1e-9
    u=np.stack(v);n=norm(u.reshape(8,-1),axis=1)
    weight=(n**-2)/(n**-2).sum()
    optimum=(u*weight[:,None,None,None]).sum(0)
    out=[]
    for key in ['optimum']+list(G):
        y=optimum if key=='optimum' else apply(A2,inp,c,key)
        if key!='optimum':assert stamp(y)==pre[(i,key)]
        losses=norm((u-y).reshape(8,-1),axis=1)/n
        risk=np.sqrt(np.mean(losses**2))
        excess=norm(y-optimum)*np.sqrt(np.mean(n**-2))
        if not out:floor=risk
        assert abs(risk**2-floor**2-excess**2)<1e-12
        out.append([i,c,key,risk,excess,max(losses),np.mean(losses),maxres])
    return out
def timing():
    keys2=list(G);rng=np.random.default_rng(135)
    for i in jobs:
        inp,c,_=setup(i)
        for rep in range(5):
            rng.shuffle(keys2)
            for key in keys2:
                q=perf_counter_ns();y=apply(A2,inp,c,key);t=perf_counter_ns()
                if rep:yield (i,key,rep,(t-q)/1.e6)
if __name__=='__main__':
    mode=sys.argv[1];check('pre.sha')
    if mode=='freeze':prepare()
    A2=dict(np.load('fresh.npz'))
    if mode=='freeze':
        with Pool(4) as p:pre=p.map(freeze_one,jobs)
        pd.DataFrame(sum(pre,[]),columns=['i','k','sig']).to_csv('pre2.csv',index=False)
        freeze('pre2.sha','unknown.py fresh.npz pre2.csv plan2.txt'.split())
    elif mode=='eval':
        check('pre2.sha')
        pre=pd.read_csv('pre2.csv').set_index(['i','k']).sig.to_dict()
        with Pool(4) as p:rows=p.map(reference,jobs)
        d=pd.DataFrame(sum(rows,[]),columns='i c k risk excess worst avg res'.split())
        d.to_csv('unregistered.csv',index=False)
        print(d.groupby('k')[['risk','excess','worst','avg']].mean()*100)
    elif mode=='time':
        check('pre2.sha')
        d=pd.DataFrame(timing(),columns='i k rep ms'.split())
        d.to_csv('timing2.csv',index=False);print(d.groupby('k').ms.median())
