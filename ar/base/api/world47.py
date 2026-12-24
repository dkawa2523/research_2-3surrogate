from base47 import *
newpars=[
 ((24,39,54),18,31,42,80,15,(16,150)),
 ((28,43,58),23,30,44,77,15,(24,166)),
 ((34,49,64,79),31,28,41,78,15,(20,163)),
 ((36,53,70),31,29,38,73,14,(49,163)),
 ((25,42,59),17,32,45,82,15,(9,157)),
 ((29,45,61),27,31,41,76,16,(27,156)),
 ((32,47,62,77),30,30,40,80,14,(17,154)),
 ((38,54,70),34,27,38,73,13,(60,165))]
cases=[make(*s) for s in newpars]
@lru_cache(None)
def matter(k,g):
    m=op(g).mesh
    r=m.r[None,:,None]/R;z=m.z[:,None,None]/H
    l=k%2
    b=[.405,.565,.53,.385][k]
    q=[2200+87000*np.exp(-((r-.57)/.2)**2-z/.33),
       1800+73000*np.exp(-((z-.47)/.19)**2-(1-r)/.25),
       85000+120000*np.exp(-((r-.23)/.31)**2-z/.29),
       75000+160000*np.exp(-((z-.66)/.27)**2-(1-r)/.22)][k]
    class Op:
        def net(self,r):return flight.operator(m,l).net(r)+q*r
        def solve(self,C,src,prev,tol):return flight.operator(m,l).solve(C+q,src,prev,tol)
    ns=dict(vars(rt),operator=lambda m,i:Op())
    funcs={f.__name__:FunctionType(f.__code__,ns,f.__name__,f.__defaults__) for f in (rt.groups,rt.check)}
    def run(d,I):
        src=space['compute'] if I==0 else physics.compute
        fn=FunctionType(src.__code__,dict(vars(physics),**funcs),'run',src.__defaults__)
        return fn((l,b),d,6.,g,target=.72) if I==0 else fn((l,b),d,I,g)
    return run
def acquire47(k):
    t=process_time();a=matter(k,'ax')(base,0)[0];c=process_time()
    h=matter(k,'ax')(base,7.5)[0];u=process_time()
    lo,hi=allowed(k%2,a)
    b=reciprocal.beta([a,h])[0];print(k,b,lo,hi,c-t,u-c,flush=True)
    np.savez(f'obs/record{k}.npz',a=a,h=h,ca=c-t,ch=u-c)
if __name__=='__main__':
    for k in range(4):acquire47(k)
