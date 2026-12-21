"""Solenoidal Galerkin representation of 3-component flow in a periodic annulus."""
import numpy as np
from scipy.sparse import bmat,block_diag,csr_matrix
from scipy.sparse.linalg import spsolve
from numpy.polynomial.legendre import legvander,leggauss
from functools import lru_cache

# normalized volume measure r dr dtheta dz/(2pi L), L=pi.
a0,b0=52.,36.
configs=[(4,3,5),(6,5,7)]
drives={'cos1':(1,.5),'sin1':(1,-.5j),'cos2':(2,.5)}
amplitudes=[1/128,1/64,1/16,1/4,1/2,4/5]

class Space:
    def __init__(self,L,K):
        self.L,self.K=L,K
        x,w=leggauss(32);r=self.r=.7+.3*x
        self.w=w*.3*r
        wb=(-1.)**np.arange(len(x))*np.sqrt((1-x**2)*w)
        M=wb[None,:]/wb[:,None]/(.3*(x[:,None]-x[None,:])+np.eye(len(x)))
        self.diff=M-np.diag(M.sum(1))
        self.phi=(1-x[:,None]**2)**2*legvander(x,L-1)
        self.psi=(1-x[:,None]**2)*legvander(x,L-1)
        self.ks=np.arange(-K,K+1)
        self.N=2*L*len(self.ks)
        self.divmax=0.
        self.F=np.zeros(self.N,dtype=complex)
        self.F[K*2*L:(K+1)*2*L]=self.basis(0,0)[:,2].conj().T@self.w
        # Fourier coefficient dictionaries, keys are axial mode shifts.
        self.A={0:np.ones_like(r),1:.13*(.8+.2*x),-1:.13*(.8+.2*x)}
        self.B={0:.85+.13*x**2}
        self.templates=[]
        for c,t in [(.54,.26),(.81,-.74)]:
            d=.24+.7*np.exp(-((r-c)/.139)**2)
            self.templates.append({0:d,1:.145*d*np.exp(1j*t),-1:.145*d*np.exp(-1j*t)})

    @lru_cache(None)
    def basis(self,m,j):
        L=self.L; k=2*j; r=self.r[:,None]; phi=self.phi; psi=self.psi
        V=np.zeros((len(r),3,2*L),complex)
        if not m and not k:
            V[:,1,:L]=psi;V[:,2,L:]=psi
        else:
            t=m*m+k*k;sgn=np.sign(m if m else k)
            V[:,0,:L]=phi/r
            V[:,1,:L]=1j*m/t*(self.diff@phi)
            V[:,2,:L]=1j*k/t*(self.diff@phi)/r
            V[:,1,L:]=sgn*k/np.sqrt(t)*psi
            V[:,2,L:]=-sgn*m/np.sqrt(t)*psi/r
        # normalize each mode by its Cholesky factor with positive real diagonal,
        # respecting conjugation under (m,j)->(-m,-j).
        S=(V*np.sqrt(self.w[:,None,None])).reshape(-1,2*L)
        T=np.linalg.cholesky(S.conj().T@S)
        V=V@np.linalg.inv(T.conj().T)
        div=(self.diff@(r*V[:,0])+1j*m*V[:,1])/r+1j*k*V[:,2]
        self.divmax=max(self.divmax,np.max(abs(div)))
        return V

    @lru_cache(None)
    def stiffness(self,m):
        blocks=[]
        for j in self.ks:
            k=2*j; V=self.basis(m,j)
            grad=(self.diff@V.reshape(len(self.r),-1)).reshape(V.shape)
            ang=1j*m*V
            ang[:,0]-=V[:,1];ang[:,1]+=V[:,0]
            ang=ang/self.r[:,None,None]
            G=np.concatenate([grad,ang,1j*k*V],axis=1)*np.sqrt(self.w[:,None,None])
            H=G.reshape(-1,2*self.L)
            blocks.append(H.conj().T@H)
        return block_diag(blocks,format='csr')

    def multiply(self,m,l,profile):
        # mode l to m; coefficients vary in r and z
        def entry(i,j):
            if i-j not in profile:return None
            u=self.basis(m,i).reshape(-1,2*self.L)
            v=self.basis(l,j)*(self.w*profile[i-j])[:,None,None]
            return csr_matrix(u.conj().T@v.reshape(-1,2*self.L))
        return bmat([[entry(i,j) for j in self.ks] for i in self.ks],format='csr')

    def axial(self,m,u):
        # axial velocity integrated with radial area weight and averaged along z
        j=self.K*2*self.L
        return self.w@(self.basis(m,0)[:,2]@u[j:j+2*self.L])

    def decompose(self,m,u):
        # squared norm in each cylindrical component
        V=np.array([self.basis(m,j)@x for j,x in zip(self.ks,u.reshape(-1,2*self.L))])
        kin=np.sum(self.w[None,:,None]*abs(V)**2,axis=(0,1))
        assert abs(kin.sum()-np.vdot(u,u).real)<1e-9*np.vdot(u,u).real
        return kin

    def conjugate(self,u):
        return u.reshape(-1,2*self.L)[::-1].conj().ravel()
