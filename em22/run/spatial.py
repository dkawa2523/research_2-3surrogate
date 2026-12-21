"""Tensorized trigonometric transforms + complex-orthogonal conjugate gradients for the v19 spatially varying PEC problem."""
from pathlib import Path
from functools import lru_cache
import ctypes as ct, os, subprocess
from model import geom,om
import numpy as np
def _load():
    cpp=Path(__file__).resolve().with_name('vector.cpp')
    lib=cpp.with_suffix('.so')
    if not lib.exists() or lib.stat().st_mtime<cpp.stat().st_mtime:
        tmp=cpp.with_suffix('.so.'+str(os.getpid()))
        subprocess.run(['g++','-std=c++17','-fPIC','-shared','-march=native','-O3','-ffast-math',str(cpp),'-o',str(tmp)],check=True)
        tmp.replace(lib)
    return ct.CDLL(str(lib))
_lib=_load()
ptr=ct.c_void_p;I=ct.c_int
_lib.make.argtypes=[I];_lib.make.restype=ptr
_lib.run.argtypes=[ptr,ptr,ptr,ptr,ct.c_double,I,ptr];_lib.run.restype=I
_lib.transform.argtypes=[ptr,ptr,I,I];_lib.transform.restype=None
@lru_cache(None)
def setup(n):
    z=np.arange(n)
    C=np.cos(np.pi*(z[:,None]+.5)*z/n)*np.sqrt(2/n);C[:,0]/=np.sqrt(2.)
    Q=np.sin(np.pi*z[:,None]*z/n)*np.sqrt(2/n)
    return _lib.make(n),C,Q.T.copy(),geom(n)[3]-1
@lru_cache(None)
def green(n):
    a,b,c=geom(n)[1]
    den=(a*a+b*b+c*c+1j*om)*(8*n**3)
    return np.stack([1j*om+a*a,a*b,1j*om+b*b,a*c,b*c,1j*om+c*c])/den
def transform(X,inv=False):
    """Physical grid to orthonormal modes (inverse if inv), padded zeros as in PEC."""
    n=X.shape[1]
    out=np.array(X, dtype='c16', order='C', copy=True)
    if out.shape not in [(3,n,n,n),(2,n,n,n)]: raise ValueError('bad shape')
    plan=setup(n)[0]
    for i,z in enumerate(out):
        row=(slice(None),)*i+(0,)
        if inv:z[row]*=np.sqrt(2.)
        _lib.transform(plan,z.ctypes.data,i,int(inv))
        if not inv:z[row]/=np.sqrt(2.)
    return out/np.sqrt(8*n**3)
def current(n,J,b):
    if J.ndim==4:
        if J.shape==(3,n,n,n):return np.ascontiguousarray(J,dtype='c16')
        f=np.zeros((3,n,n,n),complex);f[:2]=J;return f
    plan,C,T,_=setup(n)
    f=np.zeros((3,n,n,n),complex)
    f[0,:,:,b]=n*(C@J[0]@T)
    f[1,:,:,b]=n*(T@J[1]@C.T)
    return f

def conductivity(n,m,s):
    S=np.empty((3,n,n,n),float)
    S[:2]=geom(n)[3]+m
    S[2]=s
    return S

def solve(n,J,b,m,s,tol=1e-8):
    """Physical edge field, from a sheet current or arbitrary compatible physical current."""
    return solve_sigma(current(n,J,b),conductivity(n,m,s),tol)

def solve_sigma(F,S,tol=1e-8):
    """Solve (C*C/(i*omega)+S)E=-F on PEC edges with all three conductivities >=1."""
    n=S.shape[-1];F=np.ascontiguousarray(F,dtype='c16')
    D=np.ascontiguousarray(S,dtype='f8')-1.
    if F.shape!=(3,n,n,n) or D.shape!=F.shape or D.min()<0:raise ValueError('check source and positive contrast')
    E=np.empty_like(F)
    its=_lib.run(setup(n)[0],F.ctypes.data,D.ctypes.data,green(n).ctypes.data,tol,300,E.ctypes.data)
    if its<0 or not np.isfinite(E).all():raise ArithmeticError('COCG breakdown')
    return E,its
