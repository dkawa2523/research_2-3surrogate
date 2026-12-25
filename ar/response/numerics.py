"""Isolated implementation checks, no training or validation roots."""
from frozen import *
def tests1():
    Y=modes(grid());A=A0(False)
    X=taylor(A,3)
    g=grad(X,Y)
    v=np.random.default_rng(67).normal(size=g.shape)
    d=(v.transpose(0,2,1)@Y).reshape(len(X),12,18,32)
    h=1.e-5
    fd=(read_n(np.exp(X[:,0]+h*d))-read_n(np.exp(X[:,0]-h*d)))/(2*h)
    err=np.max(abs(fd-np.sum(v*g,axis=(1,2))))
    print('max gradient test error',err)
    assert err<1.e-6
    F,m=setup()
    for ray in ([.55,-.4,.8,-.9,.8],[0.,0.,1.,0.,.97],[0.,0.,0.,-.9,.9]):
        for p in [3,4,5]:
            a=np.array(ray)[None]*np.array([.8,.4,.2,.1])[:,None]
            X=taylor(a,p);v=np.array([np.mean(F(x,r,2e-12)**2)**.5 for x,r in zip(X,a)])
            print(ray,p,v,np.log2(v[:-1]/v[1:]).round(3),flush=True)
if __name__=='__main__':tests1()
