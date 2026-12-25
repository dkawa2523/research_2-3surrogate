"""Evaluate held-out amplitudes along rays of the fixed control box."""
from higher import *
def taylor(A,p):
    X=base();Y=modes(grid())
    x=X[0].reshape(1,-1)+sum(poly(A,terms(5,j))@X[j].reshape(len(X[j]),-1) for j in range(1,min(p,3)+1))
    v=np.zeros((len(A),6,864));v[:,:4]=x.reshape(-1,4,864)
    if p>3:
        with np.load(ROOT/'models/high.npz') as d:
            for j in range(4,p+1):
                v+=(poly(A[:,2:],subset(j))@d[f'c{j}'].reshape(len(subset(j)),-1)).reshape(-1,6,864)
    return (v.transpose(0,2,1)@Y).reshape(-1,4,12,18,32)
def raw():
    # pre-specified large and control cases. No library of 3D fields used.
    rng=np.random.default_rng(29124)
    for i in range(8):
        b=rng.uniform(-.95,.95,size=2)
        a=rng.uniform([.62,.78,.84],[1.,1.,1.])
        a[1]*=1 if i%4<2 else -1
        a[2]*=1 if i%2==0 else -1
        yield 'box',np.r_[b,a]
    for i in range(4):
        yield 'wall',np.r_[rng.uniform(-.9,.9,size=2),0.,[.99,-.96,.0,.98][i],[.96,.995,.985,.0][i]]
    # near-cancellation test from earlier cubic theory and variations
    for q,b,d,s,v in [[0,0,1,-1.15/2.39,2.35/2.39],[-.65,.38,.98,-.45,.985],[.75,-.23,.96,-.51,.98],[.55,.74,1,-.44,.97]]:
        yield 'directed',np.array([q,b,d,s,v])
def tests(ex=True):
    V=list(raw())
    if ex:V+=[('screen',v) for v in np.loadtxt(ROOT/'picked.csv',delimiter=',',ndmin=2)]
    for j,(group,a) in enumerate(V):
        for t in [.5,1.]:
            c=a.copy();c[2:]*=t
            for m in [grid(),grid(26,18,48)]:wall_at(c,m)
            yield j,group,t,c
def A0(ex=True):return np.stack([x[-1] for x in tests(ex)])
if __name__=='__main__':
    A=A0(False)
    print('min distance',np.linalg.norm(A[:,None]-design(151),axis=2).min())
    for j in [1,3]:
        x=taylor(A,j);n=np.exp(x[:,0])
        z=read_n(n)
        print(j,np.c_[z[::2],z[1::2],z[1::2]-2*z[::2]].round(4))
    np.savetxt('fixed.csv',A,delimiter=',')
