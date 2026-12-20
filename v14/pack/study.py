"""Fixed payload experiment. Codecs may only see modal observations of the one 2D run."""
from heat import *
from response import project
from designs import new_target
from codec import coded,decoded
from scipy.interpolate import CubicSpline
from scipy.optimize import isotonic_regression
from dataclasses import dataclass
import pandas as pd

# Shared known load, grid and basis; identical for all 2D archives
def constants():
    r,lam,V,s=cyl()
    q=.05+1.*(r>.65)
    return (q*s@V)[:8],lam[:8]
q,lam=constants()
mu=lam[1]
depths=tuple(range(2,47,4))  # 12 sheets, identical for all media; plus surface
COLD=['z32','R16','Z16','Rfit','C16','fit16','v10','v11half','v11inc','v11map','krr']
WARM=['zm','zu','zmu','Rb','Rfitb','C16b']
LABELS=COLD+WARM
EXTRA=['levelB','resR','resZ','resRB','resZB']
WARM=WARM+['resRB','resZB','levelB']
q64=np.r_[0.,np.geomspace(.04,2.e5,63)]
def curve_grid(n,b=None):
    idx=np.rint(np.linspace(0,N-1,n)).astype(int)
    if b is not None and b not in idx:
        idx[1+np.argmin(abs(idx[1:-1]-b))]=b
        idx.sort()
    return idx

def material_case(seed,kind):
    m,a=material(seed)
    rng=np.random.default_rng(seed+20273)
    if kind!='six':
        z=np.arange(N)
        bd=np.sort(rng.choice(np.arange(1,N),8,replace=False))
        a=np.exp(rng.uniform(-1.,1.,9))[np.searchsorted(bd,z,side='right')]*.2/N
        if kind=='smooth':
            m=np.linspace(m[0],m[-1],N)
        if kind=='irreg':
            R=np.exp(rng.uniform(-1.15,.6,9))[np.searchsorted(bd,z,side='right')]*.2/N
            R[bd-1]+=rng.uniform(0,.038,len(bd));R[-1]=m[-1]
            m=np.cumsum(R[::-1])[::-1]
    return m,a

def obs(mat,seed,noise=.001):
    rec=archive(seed,noise,'smooth',profile='outer',mat=mat)
    T,influx,f=observe(rec)
    assert np.max(abs(influx-q))<1.e-13
    return T/q

def map_to_a(m,u):
    mm,v,h,c=project((np.stack([m,u],1),np.ones(2),lam[:2]))
    return c/(mu*v)

def grid_weights(m,idx):
    return np.stack([np.interp(-m,-m[idx],v) for v in np.eye(len(idx))],axis=1)
def coeff_fit(A,v,anchors):
    # minimize squared error with selected raw traces enforced exactly
    if not anchors:return np.linalg.lstsq(A,v,rcond=None)[0]
    Q,R=np.linalg.qr(A[anchors].T,mode='complete')
    d=len(anchors); off=Q[:,:d]@np.linalg.solve(R[:d,:].T,v[anchors])
    P=Q[:,d:]
    return off+P@np.linalg.lstsq(A@P,v-A@off,rcond=None)[0]
def basis(m,mode,n,b=None):
    if mode.startswith('C'):
        return M(m)@np.eye(n)[(np.arange(N)*n)//N]
    return grid_weights(m,curve_grid(n,b))
def cumulative(x):
    return np.cumsum(x[::-1])[::-1]
def drop(x):return x-np.r_[x[1:],0.]
def f32(x):return np.asarray(x,dtype='<f4').tobytes()
def f16(x):return np.asarray(x,dtype='<f2').tobytes()
def read(x,typ='<f4'):return np.frombuffer(x,dtype=typ).astype(float)
def mixed(x):
    # 16 values per curve as float32, 32 as binary16, fixed indices
    ix=curve_grid(16)
    return f32(x[ix])+f16(np.delete(x,ix))
def unmix(buf):
    ix=curve_grid(16);a=np.empty(N);a[ix]=read(buf[:64]);a[np.delete(np.arange(N),ix)]=read(buf[64:],'<f2')
    return a
def group_map(g):
    return np.eye(g)[np.arange(N)*g//N]
def knots(k,b):
    # 32+32 clean factorial. Includes endpoints by construction.
    return curve_grid(32,b if k in ['zm','zmu'] else None),curve_grid(32,b if k in ['zu','zmu'] else None)
def encode(T,k,b=None):
    m=T[:,0];u=T[:,1]
    if k in EXTRA:return coded(T,k,b,curve_grid(16,b))
    if k in ['z32','zm','zu','zmu']:
        mi,ui=knots(k,b);out=f32(np.r_[m[mi],u[ui]])
    elif k in ['R16','Z16','Rb']:
        out=f32(np.r_[m,u[curve_grid(16,b)]])
    elif k in ['Rfit','Rfitb','C16','C16b']:
        # Rfit: piecewise linear in m, C16: integral of 16 blockwise leakage densities
        W=basis(m,k,16)
        i=[0] if b is None or b==0 else [0,b]
        c=coeff_fit(W,m-u if k.startswith('C') else u,i)
        out=f32(np.r_[m,c])
    elif k in ['v10','fit16']:
        # Keep original strict rejection only as a diagnostic; zero is allowed for all.
        g=6 if k=='v10' else 16;B=group_map(g)
        mat=M(m)
        H=np.stack([mat@(v[:,None]*B) for v in (T[:,1:]*q[1:]).T])
        rhs=((m[:,None]-T[:,1:])*q[1:]/lam[1:]).T
        weights=nnls(H.reshape(-1,g),rhs.ravel())[0]
        if g==6:
            # 48 float32 + 6 float64 + 4 float32 means at coarse endpoints (mixed precision for m)
            ii=np.array([0,15,31,47])
            out=f32(m)+np.asarray(weights,dtype='<f8').tobytes()+f32(m[ii]-m[ii].astype('<f4'))
        else:out=f32(np.r_[m,weights])
    elif k in ['v11half','v11inc','v11map']:
        if k=='v11half':out=mixed(m)+mixed(u)
        elif k=='v11inc':out=mixed(drop(m))+mixed(drop(u))
        else:out=mixed(m)+mixed(map_to_a(m,u))
    elif k=='krr':
        # Strong 8-mode compressed KRR with all 48 mean samples, dense low modes
        out=f16(np.r_[m,np.concatenate([T[curve_grid(j),i] for i,j in enumerate((16,16,12,12,8,8,8),1)])])
    else:raise KeyError(k)
    assert len(out)==256
    return out

def unpack(data,k,b=None):
    if k in EXTRA:
        m,v=decoded(data,k,b,curve_grid(16,b));return m,map_to_a(m,v),v
    if k=='krr':
        a=read(data,'<f2');m=a[:48];F=[m];p=48
        for j in (16,16,12,12,8,8,8):
            F.append(np.interp(-m,-m[curve_grid(j)],a[p:p+j]));p+=j
        return np.stack(F,axis=1)
    if k in ['v11half','v11inc','v11map']:
        m=unmix(data[:128]);v=unmix(data[128:])
        if k=='v11map':return m,v,None
        if k=='v11inc':m=cumulative(m);v=cumulative(v)
    elif k=='v10':
        m=read(data[:192]);m[[0,15,31,47]]+=read(data[-16:])
        return m,group_map(6)@read(data[192:-16],'<f8'),None
    elif k in ['z32','zm','zu','zmu']:
        x=read(data);mi,ui=knots(k,b)
        m=np.interp(np.arange(N),mi,x[:32]);v=np.interp(np.arange(N),ui,x[32:])
    else:
        a=read(data);m=a[:N];vals=a[N:]
        if k=='fit16':return m,group_map(16)@vals,None
        if k=='Z16':v=np.interp(np.arange(N),curve_grid(16),vals)
        elif k in ['R16','Rb']:v=np.interp(-m,-m[curve_grid(16,b)],vals)
        else:
            W=basis(m,k,16)
            v=m-W@vals if k.startswith('C') else W@vals
    return m,map_to_a(m,v),v

def krr_transfer(T,depth,l,alpha=1.e-8,shift=10.):
    # Convert first column to source-depth column by passivity + reciprocity
    if depth:
        m=T[:,0]
        ratio=np.stack([isotonic_regression(col/m,increasing=False).x for col in T.T],axis=1)
        u=np.clip(ratio,1.e-4,1.)*m[:,None]
        H=np.vstack([1./u[0],1./u[0]+np.cumsum(drop(m)[:-1,None]/(u[:-1]*u[1:]),axis=0)])
        T=u*u[depth]*H[np.minimum(np.arange(N),depth)]
    X,W=kernel((T*q,q,lam),alpha,shift)
    return X@W(l)
def transfer(state,b,l=q64):
    if isinstance(state,tuple):return direct(*state[:2],l,b)
    return krr_transfer(state,b,l)
def vectors(l):
    return CubicSpline(np.log(q64[1:]),np.eye(63))(np.log(l))
def compile_op(A,r=6):
    # common depth SVD on the same unweighted transfer table, DC retained via its own component
    d=A[:,0];u=d/norm(d)
    B=A-u[:,None]*(u@A)
    U=np.column_stack((u,np.linalg.svd(B,full_matrices=False)[0][:,:r-1]))
    U=np.linalg.qr(U)[0]
    return np.ascontiguousarray(U),np.ascontiguousarray(U.T@A)
def form_weights(l):
    l=l.ravel()
    assert np.min(l[1:])>=q64[1] and l.max()<=q64[-1] and l[0]==0
    z=np.zeros((64,len(l)));z[0,0]=1
    z[1:,1:]=vectors(l[1:]).T
    return np.ascontiguousarray(z)
def infer(op,h,w):
    U,W=op
    tmp=(W@w)*ft(h).ravel()
    return U@it(tmp.reshape((-1,)+h.shape)).reshape((len(W),-1))

def rects():
    return [new_target(i) for i in range(4)]
def cut(i,nx=23,ny=19):
    x,y=np.meshgrid((np.arange(nx)+.5)/nx,(np.arange(ny)+.5)/ny,indexing='ij')
    if i==0:
        mask=~((x>.46)&(y>.53))
        h=.03+1.*np.exp(-125*(x-.28)**2-70*(y-.73)**2)
    elif i==1:
        mask=((x-.45)**2+(y-.57)**2>.16**2)
        h=.035+.8*((y>.2)&(y<.6)&(x>.73))+.7*((x<.37)&(y>.65))
    else:
        mask=(x<.4)|(x>.6)|((y>.29)&(y<.48))
        h=.02+1.*((x<.29)&(y>.43))+.5*((x>.82)&(y<.34))
    ids=np.full(mask.shape,-1,dtype=int);ids[mask]=np.arange(mask.sum())
    A=np.zeros((mask.sum(),)*2)
    for ix,scale in [(0,nx/1.95),(1,ny/1.42)]:
        u=np.moveaxis(ids,ix,0)
        I,J=u[:-1],u[1:]; ok=(I>=0)&(J>=0)
        a,c=I[ok],J[ok]; A[a,c]=A[c,a]=-scale**2
    A[np.diag_indices(len(A))]=-A.sum(1)
    l,V=eigh(A);assert l[1]>.05
    l[0]=0
    return l,h[mask],V
@lru_cache(None)
def targets():
    res=[]
    for l,h in rects():
        res.append((l.ravel(),ft(h).ravel(),form_weights(l)))
    for j in range(3):
        l,h,V=cut(j)
        res.append((l,h@V,form_weights(l)))
    return res

def state(T,k,b=None):
    if k=='raw11':return (T[:,0],map_to_a(T[:,0],T[:,1]),T[:,1])
    if k=='rawkr':return T
    if k=='raw10':
        H=unpack(encode(T,'v10'), 'v10');return T[:,0],H[1],None
    return unpack(encode(T,k,b),k,b)
