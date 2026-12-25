from pathlib import Path
import sys,os,time,hashlib
from dataclasses import replace
import numpy as np
from scipy.constants import e,k,u
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'orig/Ar9Final/work/base'
def engine():
    os.chdir(BASE)
    sys.path.insert(0,str(BASE))
    import lab as l
    l.begin()
    return l
def bank():
    f=ROOT/'nine.npz'
    assert hashlib.sha256(f.read_bytes()).hexdigest()=='2e4d9d99f4128b60b1bbfe64c4a9e1256397299a8560761e6f69344bc6bc3558'
    return np.load(f)
def wall(mesh,b,angle,coef=(1.,0.)):
    t=np.clip((mesh.z/.1-1/12)*1.2,0,1)
    g=np.sin(np.pi*t)**2*(coef[0]+2*coef[1]*np.cos(np.pi*t))
    g[[0,-1]]=0
    W=np.full(mesh.shape,.32)
    W[:,-1,:]+=b*g[:,None]*np.cos(mesh.t-np.deg2rad(angle))
    assert W.min()>.035 and W.max()<.65
    return W
def flux(n,T):
    # Units of 10^17 m^-2 s^-1, with dr,dz for the actual grid.
    n,T=n[-1,:,:],T[-1,:,:]
    D=1.6e-4*2.687e25*k*330/3*(T+k*330/e)
    return n/(1/(.32*np.sqrt(e*T/(39.948*u)))+.05/flux.nz/D)
def gamma(x):
    flux.nz=x.shape[-3]
    return flux(x[0],x[1])
def output(x):
    return gamma(np.stack([np.exp(x[0]),np.exp(.5*x[1])]))
def weights(nr):
    # Common physical scoring region 0..141.667 mm, partial last cell when needed.
    r=np.minimum(1,np.arange(nr+1)/nr*18/17)
    return np.diff(r**2)
def harmonic(X,m):
    theta=(np.arange(X.shape[-1])+.5)*2*np.pi/X.shape[-1]
    return (X*np.exp(-1j*m*theta)).mean(-1)
