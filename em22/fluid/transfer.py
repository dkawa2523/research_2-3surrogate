"""Generate and freeze all low-dimensional forecasts before solving any target section."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

# r = interior nodes, theta = midpoint rule. All angular half-turns grid-aligned.
cases = {'m1':[(1,1.,0.)], 'm2':[(2,1.,0.)], 'm4':[(4,1.,0.)],
         'm8':[(8,1.,0.)], 'sin1':[(1,0.,1.)],
         'offset':[(0,.2,0.),(1,1.,0.)], 'mix':[(1,.6,0.),(2,.4,0.)]}
etas = [1/256,1/128,1/64,1/16,1/4,1/2,4/5]
def geometry(n):
    h=.6/(n+1)
    r=.4+h*np.arange(1,n+1)
    return h,r
def material(n,c,v):
    _,r=geometry(n)
    t=(r-.4)/.6
    a=60+20*np.cos(2*np.pi*t+c*.7)+9*np.sin(3*np.pi*t-c*.43)
    b=v*a*(.82+.17*np.sin(np.pi*t+.4*c))
    return a,b
def radii(n):
    h,r=geometry(n)
    ab=np.zeros((3,n))
    ab[1]=2/h**2
    ab[0,1:]=-(r[:-1]+h/2)/(r[:-1]*h**2)
    ab[2,:-1]=-(r[1:]-h/2)/(r[1:]*h**2)
    return ab
def radial(x,k,m,nt):
    d=radii(len(x))
    _,r=geometry(len(x))
    z=nt/np.pi*np.sin(np.pi*m/nt)
    d[1]+=k+(z/r)**2
    return solve_banded((1,1),d,x)
def snapshots(n,c,v,refine):
    nf=refine*(n+1)-1
    a,b=material(nf,c,v)
    return [radial(np.ones(nf),a+h*b,0,1)[refine-1::refine] for h in (0.,.5)]
def profile(x):
    d=radii(len(x))
    y=d[1]*x
    y[1:]+=d[2,:-1]*x[:-1]
    y[:-1]+=d[0,1:]*x[1:]
    return (1.-y)/x
def layout(n,nt,shape):
    h,r=geometry(n)
    q=(np.arange(nt)+.5)*2*np.pi/nt
    g=.62+.34*np.cos(2*np.pi*(r-.71)/.6)
    modes=[(m,A*np.cos(m*q)+B*np.sin(m*q)) for m,A,B in cases[shape]]
    return h,r,q,g,modes
def integrate(U,n,nt):
    h,r=geometry(n)
    return (U*r[:,None]).sum()*h*2*np.pi/nt
def forecast(u0,u5,nt,shape):
    n=len(u0)
    a=profile(u0)
    b=2*(profile(u5)-a)
    h,r,q,g,modes=layout(n,nt,shape)
    d=(b*g)[:,None]*sum(vec for m,vec in modes)
    base=np.broadcast_to(u0[:,None],(n,nt))
    u1=sum(-radial(b*g*u0,a,m,nt)[:,None]*vec for m,vec in modes)
    flux=lambda U:integrate(U,n,nt)
    Q0=flux(base)
    Q1=-flux(d*base**2)
    Q2=-flux(d*base*u1)
    assert abs(flux(u1)-Q1)<1e-10*Q0 and Q2>0
    ratio=np.max(abs(d)/a[:,None])
    assert ratio*max(etas)<1
    return u0,u1,Q0,Q1,Q2,ratio
def write():
    rows=[]; fields={}
    for n,nt in [(47,96),(23,48),(95,192)]:
        for c in (range(3) if n==47 else [0]):
            for v in ([.5,1.] if n==47 else [1.]):
                for refine in ([1,4] if n==47 else [1]):
                    obs=snapshots(n,c,v,refine)
                    for shape in (cases if n==47 else ['m1','m4']):
                        base,lin,q0,q1,q2,bound=forecast(*obs,nt,shape)
                        code='f'+str(len(rows));fields[code]=lin;fields[code+'base']=base
                        rows.append(dict(code=code,n=n,nt=nt,profile=c,v=v,refine=refine,shape=shape,
                           q0=q0,q1=q1,q2=q2,bound=bound,modes=len(cases[shape])))
    np.savez_compressed('prediction.npz',**fields)
    pd.DataFrame(rows).to_csv('prediction.csv',index=False)
    Path('frozen.sha').write_text(''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+' '+f+'\n'
                                  for f in ['protocol.md','transfer.py','prediction.csv','prediction.npz']))
if __name__=='__main__':write()
