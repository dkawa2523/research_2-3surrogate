"""Independent cell-center integration. Use normalized coordinates r/R,z/H and revolutions."""
import numpy as np
from functools import lru_cache
@lru_cache(None)
def axis(n,stop,rad,degree):
    # Polynomial interpolant through nearest degree+1 centers, integrated at Gauss nodes in each cell
    nodes,w=np.polynomial.legendre.leggauss(4)
    q=np.zeros(n)
    for j in range(n):
        a=j/n;b=min(stop,(j+1)/n)
        if a>=b: break
        x=(b-a)/2*nodes+(a+b)/2
        weights=w*(b-a)/2*(2*x/stop**2 if rad else 1/stop)
        start=max(0,min(j-degree//2,n-degree-1))
        st=np.arange(start,start+degree+1)
        c=(st+.5)/n
        for k,idx in enumerate(st):
            y=np.delete(c,k)
            q[idx]+=np.dot(weights,((x[:,None]-y)/(c[k]-y)).prod(axis=1))
    assert abs(q.sum()-1)<1e-11
    return q
@lru_cache(None)
def phi(n,shift,exact):
    t=(np.arange(n)+.5)/n
    a=np.arange(8)/8+shift;b=a+1/8
    if exact:
        h=np.arange(n//2+1)
        W=np.exp(2j*np.pi*((a+b)/2)[:,None]*h)*np.sinc(h/8)
        W[:,1:-1]*=2
        q=(W@np.exp(-2j*np.pi*h[:,None]*t)).real/n
    else:
        d=np.arange(n)/n
        q=sum(np.maximum(np.minimum(b[:,None],d+1/n+j)-np.maximum(a[:,None],d+j),0) for j in [-1,0,1])*8
    assert np.max(abs(q.sum(1)-1))<1e-12
    return q
def integrate(P,mask=7,shift=0.,degree=2,radius=.5,depth=1/3):
    nz,nr,nt=P.shape[-3:]
    wz=axis(nz,depth,False,degree if mask&1 else 0)
    wr=axis(nr,radius,True,degree if mask&2 else 0)
    wa=phi(nt,shift,bool(mask&4))
    wt=axis(nr,1.,True,degree if mask&2 else 0)
    B=np.tensordot(P,wz,axes=(-3,0))
    sec=(wr@B)@wa.T
    top=(wt@B).mean(-1)
    return np.concatenate([sec,top[...,None]],axis=-1)
if __name__=='__main__':
    for nz,nr,nt in [(12,18,32),(15,22,40),(18,26,48)]:
        z,r,t=np.meshgrid(*[(np.arange(n)+.5)/n for n in [nz,nr,nt]],indexing='ij')
        for a in [0,1,2]:
            for b in [0,1,2]:
                for c in [0,1,4,9]:
                    for h in [0.,1/32]:
                        y=integrate(z**a*r**b*np.cos(2*np.pi*c*t),shift=h)
                        W=(1/3)**a/(a+1)*2/(b+2)
                        v=np.r_[W*(.5)**b*np.cos(2*np.pi*c*((np.arange(8)+.5)/8+h))*np.sinc(c/8),W*(c==0)]
                        assert abs(y-v).max()<1e-12
    print('quadrature self-test passed')
