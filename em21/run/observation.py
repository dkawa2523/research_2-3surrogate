"""Known dimensionless frequency/units, layer & part labels, excitation; no material table."""
from model import *
N=24
def modes(n):
    z=np.arange(1,n)/n;u=(np.arange(n)+.5)/n
    D=n*np.diff(np.pad(np.eye(n-1),((1,1),(0,0))),axis=0)
    return z,u,D
def cal(n,k):
    z,u,D=modes(n)
    if k==3: # meridional divergence-free impressed current in the J1, -J0 basis
        lam=jn_zeros(0,1)[0]
        B=np.column_stack((D,-lam*np.eye(n)))
        w=1.+.51*np.sin(2*np.pi*u+.36)
        f=B.T@w
        return B.T@B/om,f,np.r_[z,u]
    lam=jn_zeros(1,2)[int(k==2)]
    K=(D.T@D+lam**2*np.eye(n-1))/om
    f=np.sin(np.pi*z)*(1+(.45 if k==2 else -.2)*np.cos(2*np.pi*z))
    return K,f,z
def layers(z,k):
    return np.minimum(2,(3*z).astype(int)) if k else np.zeros(len(z),int)
def fit(k,x):
    K,f,t=cal(N,k)
    L=layers(t,k)
    if k==3:L[N-1:]+=3
    # use interior stencil values only. Samples at jumps have no single material.
    keep=(np.minimum((3*t)%1.,1-(3*t)%1.)>3.01/N)
    if not k:keep=(t>1.1/N)&(t<1-1.1/N)
    v=x.astype(complex)
    y=f+1j*(K@v)
    return np.bincount(L[keep],(v.conj()*y).real[keep],minlength=6),np.bincount(L[keep],abs(v[keep])**2,minlength=6)
def identify(A,c,kind):
    if kind=='prior':
        # geometric centers from publicly specified independent bounds
        return np.array([np.sqrt(1.12*2.28),np.sqrt(60),np.sqrt(50),2.,2.,2.])
    x=fit(0,A['host'][c]) if kind!='single' else None
    if kind=='TE':
        terms=[x,fit(1,A['ta'][c]),fit(2,A['tb'][c])]
    elif kind=='single':terms=[fit(3,A['tm'][c])]
    else:terms=[x,fit(3,A['tm'][c])]
    num,den=np.sum(terms,axis=0)
    raw=num/np.maximum(den,1.e-18)
    if kind=='TE':raw[3:]=2
    return np.clip(raw,1,20)
def layout(i,n=N):
    # physical part labels on three orientations of edges. No true conductivity.
    rng=np.random.default_rng(2711+i)
    coil=['round','offset','oval','tilt'][i%4]
    b=rng.integers(6,17)
    J,_,_=cfg(n,coil,b/24,'side',0,shift=rng.uniform(.32,.68,2))
    out=np.empty((3,n,n,n),int)
    angle=rng.uniform(-np.pi,np.pi)
    cx,cy=rng.uniform(.36,.64,2);cz=rng.uniform(.36,.64)
    g=np.arange(n)/n
    for j in range(3):
        x,y,z=np.meshgrid(*[g+.5/n*(k==j) for k in range(3)],indexing='ij')
        u=(x-cx)*np.cos(angle)+(y-cy)*np.sin(angle);v=(y-cy)*np.cos(angle)-(x-cx)*np.sin(angle)
        if (i//4)%2==0:
            part1=(abs(u)<.11)&(abs(v)<.27)&(abs(z-cz)<.23)
            part2=(abs(u+.24)<.085)&(abs(v)<.19)&(abs(z-.53)<.29)
        else:
            r=np.hypot(u,v)
            part1=(abs(r-.25)<.075)&(v>-.12)&(abs(z-cz)<.20)
            part2=(abs(r-.15)<.067)&(v<.04)&(abs(z-.47)<.28)
        out[j]=np.where(part1,1,np.where(part2,2,0))+3*(j==2)
    return J,round(n*b/24),out
