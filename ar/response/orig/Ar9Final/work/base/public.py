import numpy as np
from math import pi
from scipy.constants import mu_0
from dataclasses import dataclass
R,H=.15,.10
omega=2*pi*13.56e6
probes=np.array([6.5,11.5,20.])
amps=np.array([7.,8.5,10.,13.,17.])
coil=np.array([31.,48.,65.,82.])*.001
outer=coil+.016
ar=.045
cZ=.031
rZ=.015
# radii and offsets in mm, azimuth in degrees
devices=[
((31,48,65,82),36,31,45,81,15,(148,17)),
((27,43,59,75,91),42,29,40,79,14,(31,157)),
((31,48,65,82),19,31,45,52,15,(22,152)),
((31,48,65,82),40,31,45,83,15,(60,169)),
((34,51,68,85),32,30,42,75,14,(154,12)),
((26,42,58,74,90),38,30,39,81,16,(16,144)),
((31,48,65,82),35,31,45,80,15,(145,18)),
((32,49,66,83),37,31,44,82,15,(-144,-16))]
def events(y):
    u=y[1,:,:8]-y[0,:,:8]
    c=200*u/(y[0,:,8]+y[1,:,8])[:,None]
    for s,d in enumerate(c.T):
        active=d[0]*d[-1]<0 and min(abs(d[0]),abs(d[-1]))>=2
        poly=np.polynomial.Polynomial.fit(np.log(amps),u[:,s]/amps**2,4)
        seg=[np.exp(t.real) for t in poly.roots() if abs(t.imag)<1e-8 and np.log(7)<t.real<np.log(17)]
        yield [s,int(active*np.sign(d[0])),len(seg),seg[0] if len(seg)==1 else np.nan,*d]
def sectors(x):
    nz,nr,nt=x.shape[-3:]
    w=np.clip(nz/3-np.arange(nz),0,1)/(nz/3)
    b=np.einsum("z,...zrt->...rt",w,x)
    r=np.linspace(0,1,nr+1)
    y=np.einsum("r,...rt->...t",np.diff(np.minimum(1,2*r)**2),b)
    return np.concatenate((y.reshape(*y.shape[:-1],8,-1).mean(-1),np.einsum('r,...r->...',np.diff(r*r),b.mean(-1))[...,None]),-1)
