"""Projected implicit derivatives of the Ar update map. No validation calls.
Only centered 2D nonlinear solves. 3D laws evaluated by Fourier quadrature
for directional derivatives. Linear equations solved in individual modes.
"""
from harmonics import m,B,loss,polar,spatial,spec,d
import numpy as np,sys,time
from scipy.sparse.linalg import gmres,LinearOperator
def setup(grid,b,ax):
    m.setup(17)
    shape=m.grids[grid]
    if ax:
        em=m.physics.Vacuum(m.physics.Mesh(*shape[:2],1),shape[3],0)
    else:em=m.getop(grid)
    m.model49.emop=lambda g:em
    m.physics.fac52=lambda n:1.-loss(n,b)
    exec(m.patched52(m.chk),m.physics.__dict__)
    fn=m.exact(17,'53',False)
    f=fn.__closure__[list(fn.__code__.co_freevars).index('fn')].cell_contents
    ns=dict(f.__globals__)
    src=m.patched52(m.raw)
    if ax:
        src=src.replace('return np.stack((n,T,P,h+r)),','return (x,P),')
    else:
        src=src.replace('tol=None','tol=None,state=None').replace('    for it in range(110):','    n,T,h,r=np.exp(state);T=np.sqrt(T)\n    for it in range(1):')
        src=src.split('        if abs(f).max()')[0]+'        return f,np.stack((n,T,P,h+r))\n'
    exec(src,ns)
    return em,ns['compute']
def basis(grid,b,I,h=.002,detail=True):
    tic=time.process_time()
    ax,solve=setup(grid,b,True)
    (x0,P),z=solve(m.media[17][:2],B,I,'53',tol=1.e-11)
    base=np.stack([np.exp(x0[0]),np.exp(x0[1]/2),P,np.exp(x0[2])+np.exp(x0[3])])
    mean=polar(base).ravel()
    em,f=setup(grid,b,False);mesh=em.mesh
    theta=mesh.t;dims=x0.shape[:-1];n=np.prod(dims);calls=0
    def cos(k):return np.cos(k*theta)
    def lift(a,k):return a.reshape(dims)[...,None]*cos(k)
    def step(x,c):
        nonlocal calls
        calls+=1
        ext=spatial(grid,c);em.last=None
        old=em._circuit;em._circuit=lambda _:ext
        try:return f(m.media[17][:2],B,I,'53',tol=1.e-10,state=x)
        finally:em._circuit=old;em.last=None
    def proj(u,k):return (2*(u@cos(k))/mesh.nt).ravel()
    zerof,zeroY=step(np.broadcast_to(x0,(*dims,mesh.nt)),{})
    if detail:print('ax',grid,b,I,mean,'max mismatch',abs(zerof).max(),'cpu',time.process_time()-tic,flush=True)
    assert abs(zerof).max()<5.e-8
    def linear(k,rhs):
        def jac(v):
            norm=abs(v).max()
            if norm==0:return v
            s=1.e-4/norm
            u,_=step(x0+s*lift(v,k),{})
            # pure Fourier direction contains no quadratic term at its own order.
            return -proj(u-zerof,k)/s
        start=calls
        a,code=gmres(LinearOperator((n,n),matvec=jac,dtype=float),rhs,rtol=2.e-6,restart=30,maxiter=3)
        if detail:print('linear',k,'steps',calls-start,'code',code,'norm',abs(a).max(),flush=True)
        if code!=0:raise ArithmeticError((k,code))
        return lift(a,k)
    def output(Y):return spec(polar(Y),1).real
    def driven(k):
        s=.0003
        a,_=step(x0+0.*cos(k),{k:s})
        return linear(k,proj(a-zerof,k)/s)
    x2=driven(2);x3=driven(3);L=x2+x3
    def eval2(s,r,quad=0.):
        p,Yp=step(x0+s*L+s*s*quad,{2:s,3:s})
        v,Ym=step(x0-s*L+s*s*quad,{2:-s,3:-s})
        return (p+(-1)**r*v-zerof*(1+(-1)**r))/(2*s**r),(output(Yp)+(-1)**r*output(Ym))/(2*s**r)
    u,ymix=eval2(h,2)
    w1=linear(1,proj(u,1))
    w4=linear(4,proj(u,4))
    w=w1+w4
    _,y2=eval2(h,2,w)
    r3,y03=eval2(h,3,w)
    z3=linear(1,proj(r3,1))
    # polarization of the cubic output, cubic perturbation changes sign
    a,Yp=step(x0+h*L+h*h*w+h**3*z3,{2:h,3:h})
    a,Ym=step(x0-h*L+h*h*w-h**3*z3,{2:-h,3:-h})
    y3=(output(Yp)-output(Ym))/(2*h**3)
    _,Yf=step(x0+0.*cos(1),{2:h,3:h})
    frozen=output(Yf)/h**2
    x1=driven(1)
    def apply(a):
        return step(x0+a*x1,{1:a})[1]
    y1=(output(apply(h/4))-output(apply(-h/4)))/(h/2)
    qp,Yp=step(x0+h*(x1+x2),{1:h,2:h})
    qm,Ym=step(x0-h*(x1+x2),{1:-h,2:-h})
    mix12=linear(1,proj((qp+qm-2*zerof)/(2*h*h),1))
    yp=step(x0+h*(x1+x2)+h*h*mix12,{1:h,2:h})[1]
    ym=step(x0-h*(x1+x2)+h*h*mix12,{1:-h,2:-h})[1]
    ymix12=(output(yp)+output(ym))/(2*h*h)
    a=-y2[2]/y1[2]
    print('cancel P',a,'direct',y1/mean,'cross',ymix12/mean,'cubic',(y3+ymix12*a)/mean,flush=True)
    info=dict(y1=y1,ymix12=ymix12,alpha=a,grid=grid,b=b,I=I,h=h,mean=mean,Q=z[6],P0=P[...,0],x0=x0[...,0],y2=y2,y3=y3,frozen=frozen,
          n2=proj(x2,2),n3=proj(x3,3),nab=proj(w1,1),naa=proj(w4,4),nc=proj(z3,1),
          nofeedback=ymix,effort=calls,cpu=time.process_time()-tic)
    print('Y2',y2/mean,'Y3',y3/mean,'frozen',frozen/mean,'CPU',info['cpu'],flush=True)
    return info
def save(args):
    grid,b,I,h=args
    name=d/f'complete_{grid}_{b:.2f}_{I:.1f}_{h:.4f}.npz'
    if name.exists():return str(name)
    result=basis(*args)
    np.savez_compressed(name,**result);return str(name)
if __name__=='__main__':
    print(save((sys.argv[1],*map(float,sys.argv[2:]))))
