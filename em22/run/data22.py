from local22 import *
def layout22(i,f=0):
    rng=np.random.default_rng(14891+i+f*8000)
    coil=['round','offset','oval','tilt'][i%4]
    b=int(rng.integers(11,20))
    J,_,_=cfg(n,coil,b/n,'side',0.,shift=rng.uniform(.32,.68,2))
    lab=np.zeros((3,d,n,n),int)
    theta=rng.uniform(-np.pi,np.pi);a,r=np.cos(theta),np.sin(theta)
    cx,cy=rng.uniform(.36,.64,2)
    for j in range(3):
        k,x,y=np.ogrid[:d,:n,:n]
        z=(k+(1. if j<2 else .5))/d
        x=(x+.5*(j==0))/n-cx;y=(y+.5*(j==1))/n-cy
        u=x*a-y*r;v=x*r+y*a
        if f==0:
            if (i//4)%2==0:
                first=(abs(u)<.105)&(abs(v)<.22)&(z>.25)
                second=(abs(u+.2)<.08)&(abs(v-.07)<.24)&(z<.8)
            else:
                first=(abs(np.hypot(u,v)-.22)<.075)&(u<.09)&(z>.31)
                second=(abs(np.hypot(u,v)-.15)<.059)&(u>.085)&(z<.84)
        else:
            if (i//4)%2==0:
                first=(abs(u+.16*z)<.25)&(abs(v)<.27)&(abs(v)>.1)&(abs(z+.87*u-.64)<.31)
                second=(abs(u+.07)<.15)&(abs(v)<.055)&(abs(z-.6)<.39)
            else:
                first=((u/.28)**2+(v/.29)**2+((z-.58-.55*u)/.45)**2<1)&(v<.07)
                second=(abs(u-.2*z)<.16)&(abs(v-.16)<.069)&(abs(z-.52)<.38)
        lab[j]=np.where(first,1,np.where(second,2,0))+3*(j==2)
    return J,b,lab
def decode(xt,xz,obs='both'):
    if obs in ('both','te','avg','zfixed','zhost','paired','native'):
        w=recover21(xt,False)
        if obs=='te':w[3:]=2.5
        elif obs=='native':w=profile(xt,False);w[3:]=profile(xz)[3:]
        elif obs=='paired':w[3:]=profile(xz)[3:]
        else:w[3:]=recover21(xz)[3:]
        if obs=='avg':w[:3,1:]=w[:3,1:].mean(1)[:,None];w[3:]=w[3:].mean(1)[:,None]
        if obs=='zfixed':w[3:]=w[3:].mean(1)[:,None]
        if obs=='zhost':w[3:]=w[3]
    elif obs=='tm':w=recover21(xz)
    else:raise ValueError(obs)
    return w
def sample(w):
    # Match known depths in a physical part. Do not use calibration interface nodes.
    return np.vstack([w[:3,np.arange(2,24,3)],w[3:,np.arange(1,24,3)]])
def medium(label,q):
    S=q[label,np.arange(d)[None,:,None,None]]
    S[:2]*=g.h[:,None,None]
    return S
def choose(q,base):
    if base=='host':return Layer(q[0],q[3])
    if base=='avg':return Layer(q[:3].mean(0),q[3:].mean(0))
    if base=='mid':
        t=np.array([np.sqrt(x.min(0)*x.max(0)) for x in (q[:3],q[3:])])
        return Layer(*t)
    if base=='flat':return Layer(np.full(d,3.),np.full(d,2.5))
    raise ValueError(base)
def result(inp,xt,xz,kind,base,m,obs='both'):
    q=sample(decode(xt,xz,obs));J,b,lab=inp;S=medium(lab,q)
    return solve22(S,choose(q,base),J,b,kind,m)
