from records import *
def physical(c,m=N):
    rng=np.random.default_rng(120271+c)
    base=rng.uniform([1.8,6,6,2.25,2.25,2.25],[2.5,9,9,2.75,2.75,2.75])
    def texture(a,d):
        center=np.linspace(0,1,601)
        k=np.arange(1,7)[:,None]*np.pi
        amp=rng.normal(size=6)/np.arange(1,7)**.68
        z=amp@np.cos(k*center)
        return a+d*(amp@np.cos(k*(np.arange(m)+off)/m))/abs(z).max()
    rows=[]
    for j,a in enumerate(base):
        off=0 if j<3 else .5
        d=(a-1)*rng.uniform(.70,.95) if j==0 else (a*rng.uniform(.45,.70) if j<3 else rng.uniform(1.,1.24))
        rows.append(texture(a,d))
    return np.array(rows)
def capture(w,tm=True,ds=1):
    n=3*N*ds
    K,f=system(n,tm)
    theta=w.flatten()[1:] if tm else w[:3].flatten()[1:]
    u=np.linalg.solve(np.diag(theta)-1j*K,f)
    z=u[ds-1:n-1:ds]
    if tm:z=np.r_[z,u[n-1+ds//2::ds]]
    return z.astype('c8')
def build(C):
    np.savez('records.npz',**{name:np.array([capture(physical(c,ds*N),tm,ds) for c in C]) for name,tm,ds in
    [('tm',True,1),('te',False,1),('tm3',True,3),('te3',False,3)]})
if __name__=='__main__':
    build(range(28))
