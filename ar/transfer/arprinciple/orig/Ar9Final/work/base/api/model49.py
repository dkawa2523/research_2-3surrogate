from medium48 import *
from closure import Local
old_init=Local.__init__
media=[(0,.33,.005,.50, 2.e3,0),(1,.67,.99,.50, 6.e5,1),(0,.37,.02,.15, 1.2e4,1),(1,.63,.91,.88, 3.8e5,0),(0,.47,.07,.035, 7.e4,0),(1,.51,.64,.30, 2.4e4,1),(0,.59,.8,.08, 1.7e5,1),(1,.41,.007,.76, 4.e3,0)]
def quench(m,k):
    r=m.r[None,:,None]/R;z=m.z[:,None,None]/H
    return media[k][4]*[.3+1.6*np.exp(-((r-.36)/.26)**2-z/.42)+.9*r**4,1.7+np.sin(2*np.pi*r)*np.cos(np.pi*z)-.54*r][media[k][5]]
active=None
def walls(gamma,a):
    global active
    if active==(gamma,a):return
    active=(gamma,a)
    physics.centre[4]=gamma
    assert centre[4]==gamma
    rt.t=(*rt.t[:4],gamma)
    rt.operator.cache_clear();flight.operator.cache_clear();exact.cache_clear()
    type(physics.gas).wallmul=lambda g,m:a
    def init(x,*args,**kwargs):
        old_init(x,*args,**kwargs)
        x.a=a
    Local.__init__=init
@lru_cache(8)
def exact(k,g,W=True):
    l,b,gamma,a=media[k][:4];walls(gamma,a)
    m=emop(g).mesh
    q=quench(m,k)
    class Op:
        def net(self,r):return flight.operator(m,l).net(r)+q*r
        def solve(self,C,src,prev,tol):return flight.operator(m,l).solve(C+q,src,prev,tol)
    ns=dict(vars(rt),operator=lambda m,i:Op())
    funcs={f.__name__:FunctionType(f.__code__,ns,f.__name__,f.__defaults__) for f in (rt.groups,rt.check)}
    src=space['compute'] if W else physics.compute
    fn=FunctionType(src.__code__,dict(vars(physics),op=emop,**funcs),'run',src.__defaults__)
    if W:return lambda d,w:fn((l,b),d,6.,g,target=w)
    return lambda d,i:fn((l,b),d,i,g)
def axial(k):
    out=[]
    for w in (.012,.03,.075,.18,.36,.72,1.44,2.88,5.76,11.52):
        try:
            x,b=exact(k,'ax')(base,w)
            out.append([k,w,b[-1],b[0],max(b[1:6])])
        except Exception as e:print('bad',k,w,repr(e)[:70],flush=True)
    print(k,np.round(np.array(out)[:,1:3].T,5),flush=True)
    return out
if __name__=='__main__':
    with Pool(4) as pool:out=pool.map(axial,range(len(media)))
    pd.DataFrame(sum(out,[]),columns='k W I it res'.split()).to_csv('design49/explore.csv',index=False)
