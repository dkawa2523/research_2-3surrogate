from core48 import *
@lru_cache(None)
def emop(g):
    if g=='P':return Poly(op('X').mesh,10,6,8)
    return op(g)
@lru_cache(None)
def medium(k,g,W):
    m=emop(g).mesh
    r=m.r[None,:,None]/R;z=m.z[:,None,None]/H
    b=[.447,.537][k]
    q=[16000+91000*np.exp(-((r-.49)/.22)**2-((z-.26)/.33)**2)+47000*r**3,
       97000+145000*np.exp(-((r-.69)/.25)**2-((z-.69)/.19)**2)+74000*(1-r)*z][k]
    class Op:
        def net(self,r):return flight.operator(m,k).net(r)+q*r
        def solve(self,C,src,prev,tol):return flight.operator(m,k).solve(C+q,src,prev,tol)
    ns=dict(vars(rt),operator=lambda m,i:Op())
    funcs={f.__name__:FunctionType(f.__code__,ns,f.__name__,f.__defaults__) for f in (rt.groups,rt.check)}
    src=space['compute'] if W else physics.compute
    fn=FunctionType(src.__code__,dict(vars(physics),op=emop,**funcs),'run',src.__defaults__)
    if W:return lambda d,w:fn((k,b),d,6.,g,target=w)
    return lambda d,i:fn((k,b),d,i,g)
def acquire():
    for k in range(2):
        t=process_time()
        x,z=medium(k,'ax',True)(base,.72);ta=process_time()-t
        h,u=medium(k,'ax',False)(base,7.5);th=process_time()-t-ta
        print(k,reciprocal.beta([x,h]),allowed(k,x),z[-1],u[6],ta,th)
        np.savez(f'base48/record{k}.npz',a=x,h=h,ca=ta,ch=th)
if __name__=='__main__':acquire()
