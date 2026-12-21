"""In-place damped curl-curl Jacobi on PEC edges. J is positive physical impressed current."""
from pathlib import Path
from functools import lru_cache
import ctypes as ct, os, subprocess
import numpy as np

def _load():
    cpp=Path(__file__).resolve().with_name('smooth.cpp')
    lib=cpp.with_suffix('.so')
    if not lib.exists() or lib.stat().st_mtime<cpp.stat().st_mtime:
        tmp=cpp.with_suffix('.so.'+str(os.getpid()))
        subprocess.run(['g++','-std=c++17','-fPIC','-shared','-march=native','-O3','-ffast-math',str(cpp),'-o',str(tmp)],check=True)
        tmp.replace(lib)
    fn=ct.CDLL(str(lib)).jacobi
    I,D,P=ct.c_int,ct.c_double,ct.c_void_p
    fn.argtypes=[I,P,P,P,I,D,D,P]
    fn.restype=None
    return fn
_step=_load()

def relax(W,S,F,steps=2,damping=.5,omega=4*np.pi**2):
    n=W.shape[-1]
    assert W.shape==S.shape==F.shape==(3,n,n,n) and W.flags.writeable
    assert W.flags.c_contiguous and S.flags.c_contiguous and F.flags.c_contiguous
    assert W.dtype==F.dtype==np.complex128 and S.dtype==np.float64
    scratch=np.empty_like(W)
    _step(n,W.ctypes.data,S.ctypes.data,F.ctypes.data,steps,damping,omega,scratch.ctypes.data)
    return W
