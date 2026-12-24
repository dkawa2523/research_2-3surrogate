"""Axisymmetric equilibrium, features and reduced prediction; inference only NumPy."""
import numpy as np
from pathlib import Path
mid=np.array([11.5,31.,3.,.32,47.,0.])
half=np.array([4.,5.,.5,.10,2.5,4.])
N=12*18*32*4
methods=('direct','init','retain','density','shield','classic','scale','wall')
ranks=(7,15,22,27,35,41)
def inputs(pt):
    u=(pt-mid)/half
    u[:,0]=np.log(pt[:,0]/mid[0])/(half[0]/mid[0])
    return u
def axial_basis(pt):
    z=inputs(pt)[:,:4];return np.c_[np.ones(len(z)),z,z*z]
def bcoef(p,X):
    return np.linalg.solve(axial_basis(p),X.reshape(9,-1))
def material(Z,P):
    n=np.exp(Z[:,0]);T=np.exp(.5*Z[:,1])
    ln=np.log(T);omega=2*np.pi*13.56e6
    nu=.55*P[:,None,None]/(1.380649e-23*330)*2.336e-14*T**1.609*np.exp(.0618*ln**2-.1171*ln**3)
    return n,T,nu/omega
def drive_avg(x):return x[:,:4,:9].mean(1)@np.diff(np.linspace(0,1,10)**2)
def wall_coordinate(n,t,pt):
    k=1.380649e-23;qe=1.602176634e-19;mass=39.948*1.66053906892e-27
    D=1.6e-4*2.687e25*(k*330)/pt[:,2,None,None]*(t+k*330/qe)
    dr=.15/18;dz=.10/12
    v=pt[:,3,None,None]*np.sqrt(qe*t/mass)
    wz=n/(1/v+.5*dz/D);wr=n/(1/v+.5*dr/D)
    area=.5*dr**2*np.arange(1,36,2)
    num=(wz[:,0]+wz[:,-1])@area+wr[:,:,-1].sum(1)*.15*dz
    den=(D*n).sum(1)@area*dz
    return np.log(.075**2*num/den)
def state(pt,key,coef):
    u=inputs(pt)
    if key in ('splice','plain'):
        # exploratory. Only the split-interaction column is replaced, preserve original single response.
        if key=='splice':
            switch,B=state(pt,'density',coef)
            return np.c_[u,switch[:,0]],B
        B=(axial_basis(pt)@coef).reshape(-1,4,12,18) if coef.size else None
        v0=.55*pt[:,2]/(1.380649e-23*330)*2.336e-14*2.5**1.609*np.exp(.0618*np.log(2.5)**2-.1171*np.log(2.5)**3)/(2*np.pi*13.56e6)
        switch=2*np.log(pt[:,0]/11.5)+np.log(pt[:,2]/3.)-np.log1p(v0*v0)
        return np.c_[u,switch],B
    B=None
    if key=='classic':u=(pt-mid)/half
    if key in ('init','retain','density','shield','wall','scale','nonly','coupled','phase'):
        B=(axial_basis(pt)@coef).reshape(-1,4,12,18)
    if key in ('density','shield','wall','scale','nonly','coupled','phase'):
        n,t,v=material(B,pt[:,2])
        if key in ('density','nonly'):
            u[:,0]=(np.log(drive_avg(n))-1)/.75
        elif key=='scale':
            v0=.55*pt[:,2]/(1.380649e-23*330)*2.336e-14*2.5**1.609*np.exp(.0618*np.log(2.5)**2-.1171*np.log(2.5)**3)/(2*np.pi*13.56e6)
            u[:,0]=(2*np.log(pt[:,0]/11.5)-.5*np.log1p(v0**2)+.1)/.75
        else:
            val=drive_avg(n/(v+1j))
            u[:,0]=(np.log(abs(val))-1)/.75
            if key in ('wall','coupled'):
                u[:,3]=wall_coordinate(n,t,pt)
            if key in ('phase','coupled'):u[:,2]=(np.angle(val)+1.1)/.1
    return u,B
def basis(u,rank):
    if u.shape[1]==7:
        assert rank==15
        vals=basis(u[:,:6],rank)
        vals[:,12]=u[:,5]**2*u[:,6]
        return vals
    x,y,p,a,z,s=u.T
    one=np.ones_like(x)
    U=np.c_[one,u[:,:5]]
    if rank==7:return np.c_[U,s*s]
    # rows for identical primary/background and divided excitation
    pair=(s*s)[:,None]*U
    pure=np.c_[U,x*x,y*y,p*p,a*a,z*z]
    if rank==15:return np.c_[pure,pair[:,[0,1,2,5]]]
    focus=np.c_[pure,x*y,x*p,x*a,x*z,y*z]
    if rank==22:return np.c_[focus,pair]
    full=np.c_[focus,y*p,y*a,p*a,p*z,a*z]
    if rank==27:return np.c_[full,pair]
    high=np.c_[full,x**3,y**3,p**3,a**3,z**3,x*x*z,x*z*z,x*x*y]
    if rank==35:return np.c_[high,pair]
    full3=np.c_[high,x*x*p,x*x*a,x*y*y,x*p*p,x*a*a,x*y*z]
    if rank==41:return np.c_[full3,pair]
    raise ValueError(rank)
def moment(y):
    v=np.einsum('bjkq,k->bq',y[:,:4,:9],np.arange(1,18,2))
    return v@np.cos((np.arange(32)+.5)*np.pi/16)/v.sum(1)
def infer(pt,method,rank,coef,R,W,allfields=False):
    u,b=state(pt,method,coef)
    W=W if allfields else W[:,:N//4]
    q=np.linalg.solve(R.T,basis(u,rank).T).T
    h=(q@W).reshape(len(pt),-1,12,18,32)
    if method in ('retain','density','shield','wall','scale','coupled','phase'):
        h+=b[:,:h.shape[1],:,:,None]
    vals=np.exp(h)
    if allfields:
        vals[:,1]=np.sqrt(vals[:,1]);vals[:,[0,2,3]]*=1e17
        return vals
    return moment(vals[:,0])
