"""Lift each slab solution into a full-grid PEC solution without using the
analytical air trace. Air is solved by a coordinate-space sparse factorization.
Run from run/, one process. Output values are dimensionless, not percentages.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from scipy.fft import idct,dst
from scipy.sparse import diags,kronsum
from scipy.sparse.linalg import splu
from numpy.linalg import norm
from roi_forecast import variants, Green, ref, om

def lap(n,neumann=False):
    a=np.full(n,2.)
    if neumann:
        a[0]=a[-1]=1.
    return diags((-np.ones(n-1),a,-np.ones(n-1)),(-1,0,1))

class Air:
    def __init__(self,n,d):
        self.n=n;self.d=d
        # Flatten in C order with dimensions x (Neumann), y and z (Dirichlet).
        self.hodge=splu(kronsum(lap(n-1),lap(n-1)).tocsc())
        self.xy=splu(kronsum(kronsum(lap(n-d-1),lap(n-1)),lap(n,True)).tocsc())
    @staticmethod
    def solve(fac,r):
        return (fac.solve(r.real.ravel())+1j*fac.solve(r.imag.ravel())).reshape(r.shape)
    def lift(self,x,j,b):
        n,d=self.n,self.d
        a=np.zeros((3,n,n,n),complex)
        a[:2,:,:,1:d+1]=x[:2].transpose(0,2,3,1)
        a[2,:,:,:d]=x[2].transpose(1,2,0)
        div=np.diff(a[0,:,1:,d],axis=0)+np.diff(a[1,1:,:,d],axis=1)
        # Physical nodal potential for the irrotational interface trace.
        psi=np.pad(-self.solve(self.hodge,div)/n,1)
        source=np.zeros_like(a)
        for i in (0,1):
            y=a[i].swapaxes(i,0)
            m=j[i].swapaxes(i,0)
            sheet=n*dst(idct(m[:,1:],type=2,axis=0,norm='ortho'),type=1,axis=1,norm='ortho')
            source[i].swapaxes(i,0)[:,1:,b]=sheet
            u=y[:,1:,d]-n*np.diff(psi.T if i else psi,axis=0)[:,1:n]
            rhs=np.zeros((n,n-1,n-d-1),complex)
            rhs[:,:,0]=u
            rhs[:,:,b-d-1]-=1j*om*sheet/n**2
            y[:,1:,d+1:]=self.solve(self.xy,rhs)
        # Two scalar-potential extensions differ only by an air gradient
        # with zero trace on both the interface and all outer walls.
        v=[]
        for taper in [np.arange(n-d+1)==0,np.linspace(1.,0.,n-d+1)]:
            phi=psi[:,:,None]*taper
            e=a.copy()
            for i in (0,1):
                e[i,:,:,d+1:]+=n*np.diff(phi,axis=i)[:n,:n,1:-1]
            e[2,:,:,d:]=n*np.diff(phi,axis=2)[:n,:n,:]
            v.append(e)
        return v,source

def curl(x):
    def D(i,j):return np.diff(np.pad(x[j],[(0,int(k!=j)) for k in range(3)]),axis=i)
    return [len(x[0])*(D((i+1)%3,(i+2)%3)-D((i+2)%3,(i+1)%3)) for i in range(3)]
def adjoint(h,n):
    def Dt(i,j):return -np.diff(h[j],axis=i,prepend=0,append=0)
    y=np.zeros((3,n,n,n),complex)
    for i in range(3):
        j=(i+1)%3;k=(i+2)%3
        sl=tuple(slice(1,n) if a!=i else slice(None) for a in range(3))
        y[i][sl]=n*(Dt(k,j)-Dt(j,k))[sl]
    return y
def div(x):
    return sum(np.diff(x[i],axis=i)[tuple(slice(1,None) if j!=i else slice(None) for j in range(3))] for i in range(3))
def inspect(air,g,U,S,J,b):
    n,d=g.n,g.d
    vec,src=air.lift(U,J,b)
    sigma=np.zeros(src.shape)
    sigma[:2,:,:,1:d+1]=S[:2].transpose(0,2,3,1)
    sigma[2,:,:,:d]=S[2].transpose(1,2,0)
    p=2*g.power(U,S).sum()
    hs=[curl(e) for e in vec]
    out=[]
    for e,h in zip(vec,hs):
        work=np.vdot(e,src)
        r=sigma*e+src-1j/om*adjoint(h,n)
        out.append([norm(r)/norm(src),norm(div(src))/norm(src),
                    norm(div(sigma*e))/norm(sigma*e),abs(work.real+p)/p,
                    abs(work.imag-sum(norm(z)**2 for z in h)/om)/abs(work.imag),
                    abs(p-np.vdot(e,sigma*e).real)/p])
    gauge=np.sqrt(sum(norm(a-b)**2 for a,b in zip(*hs))/sum(norm(a)**2 for a in hs[0]))
    return [*np.max(out,axis=0),gauge,norm(vec[0]-vec[1])/norm(vec[0])]
if __name__=='__main__':
    n=24;air=Air(n,n//3);rows=[]
    for i in range(4):
        for drive,g,p,J,b,D in variants(i,n):
            for sign in (-1,1):
                s=2.6+sign*1.4*np.sin(2*np.pi*(np.arange(g.d)+.5)/g.d+.28)
                G=Green(g,p,s)
                for eta in (1/1024,1.):
                    S=np.broadcast_to(G.B,(3,g.d,n,n)).copy()
                    S[:2]+=eta*D*g.h[:,None,None]
                    U,r=ref(G,J,b,S,tol=1e-12)
                    rows.append([i,drive,b,sign,eta,r,*inspect(air,g,U,S,J,b)])
    a=pd.DataFrame(rows,columns='i drive b sign eta reduced full continuity_coil continuity_slab joule reactive cells gauge_curl gauge_field'.split())
    print(a.iloc[:,5:].agg(['min','max']).T)
    assert a.iloc[:,5:-1].max().max()<1.e-8
    a.to_csv('aircheck22.csv',index=False)
