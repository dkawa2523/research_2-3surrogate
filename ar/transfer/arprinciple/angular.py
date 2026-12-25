"""O(2) equivariant representation of scalar fields under three m=1 drives."""
import domain as old
from domain import *
import itertools
from common import weights,harmonic
def coords():return np.c_[old.coords(),np.zeros((9,2))]
def design(seed):
    return np.c_[old.design(seed),np.pi*2*qmc.LatinHypercube(2,seed=seed+307).random(56)]
def held():
    # 12 new backgrounds. Omit both aligned and orthogonal relative phases as the base.
    rng=np.random.default_rng(345902)
    out=[]
    for j in range(12):
        freq=rng.uniform(-.9,.72)
        a=rng.uniform(.22,.74,3)*rng.choice([-1,1],size=3)
        drives=rng.uniform([.46,.57,.56],[.99,.98,.98])
        alpha=np.deg2rad([42,75,117,148][j%4]+rng.uniform(-8,8))
        beta=np.deg2rad([14,63,101,154,218,310][j%6]+rng.uniform(-7,7))
        for deg in (0,90,180,270):out.append(np.r_[freq,a,drives,alpha,beta+np.deg2rad(deg)])
    return np.array(out)
def wall(x,m):
    B,D=shapes(m.nr,m.nz)
    z0=.32+np.einsum('i,ijk->jk',x[1:4],B)
    z1=.145*np.einsum('i,ijk,it->jkt',x[5:7],D,np.cos(m.t-x[7:,None]))
    w=z0[...,None]+z1
    assert w.min()>.04 and w.max()<.62,(x,w.min(),w.max())
    return w
def zed(x):
    a=x[:,4:7].astype(complex)
    a[:,1:]*=np.exp(-1j*x[:,7:9])
    return a
two=list(comb(range(3),2));three=list(comb(range(3),3))
group=np.array([three.index(tuple(sorted((i,j,k)))) for i,j in two for k in range(3)])
def columns(x):
    x=np.atleast_2d(x)
    b=x[:,:4];i=b[:,:1];z=zed(x)
    def cross(v,w):return (v[:,:,None]*w[:,None,:]).reshape(len(v),-1)
    gram=np.column_stack([(z[:,l]*z[:,k].conj()).real for l,k in two])
    q=z[:,two].prod(-1);tr=z[:,three].prod(-1)
    return [np.c_[oldcols(x[:,:7])[0][:,:15],gram,i*i*b,i*gram],np.c_[z,cross(z,b),cross(z,i*b),cross(q,z.conj())],np.c_[q,i*q],tr]
def oldcols(x):
    bb=x[:,:4];b=bb[:,list(comb(range(4),2))].prod(-1)
    return [np.c_[np.ones(len(bb)),bb,bb*bb,b[:,[1,2,3,5,6,8]]]]
def realmatrix(Z):
    return np.vstack([Z.real,-Z.imag]) if np.iscomplexobj(Z) else Z
def matrices(A):
    L=[];B=[];Q=[]
    for Z in columns(A):
        q,r=np.linalg.qr(realmatrix(Z),mode='reduced')
        L.append(np.linalg.inv(r));B.append(q);Q.append(np.linalg.cond(r))
    return L,B,Q
def fourier(m):
    u=np.arange(1,4)[:,None]*m.t
    return np.vstack([np.ones(m.nt),2**.5*np.cos(u),2**.5*np.sin(u)])
def eval_on(coeff,B,Y):
    a=[b@c for b,c in zip(B,coeff)];n=len(B[0])
    return (np.stack([v[:n] for v in a]+[v[n:] for v in a[1:]],axis=-1)@Y).reshape(n,-1,12,18,32)
def project(samples,B,Y):
    s=samples.reshape(len(samples),-1,32)@Y.T/32
    return [B[0].T@s[...,0]]+[B[j].T@np.vstack([s[...,j],s[...,j+3]]) for j in (1,2,3)]
def lift(C,ablate=False):
    assert C.shape[0] in (90,98)
    if C.shape[0]==98 and not ablate:return C
    v=C[58:-22]
    same=v if len(v)==10 else np.stack([v[group==i].sum(0) for i in range(10)])
    return np.vstack([C[:58],same[group]/np.bincount(group)[group,None],C[-22:]])
def decode(C,A,ablate=False):
    B=[realmatrix(v) for v in columns(A)]
    return eval_on(np.split(lift(C,ablate),[31,76,88]),B,fourier(grid()))
def predict(model,A,ablate=False):
    z=decode(model,A,ablate)
    return np.stack([np.exp(z[:,0]),np.exp(z[:,1]/2),z[:,4]*amp(A)[:,None,None,None]**2,np.exp(z[:,2])+np.exp(z[:,3])],axis=1)
def test():
    import learn
    for s in (87,242,601):
        A=design(s);U=np.c_[A[:,:7],np.zeros((56,2))]
        for x in (A,U):
            print(s,'random' if x is A else 'aligned',[(np.linalg.matrix_rank(realmatrix(z)),len(z.T),round(np.linalg.cond(realmatrix(z)),1)) for z in columns(x)])
        b=np.random.default_rng(s).normal(size=(90,216))
        np.testing.assert_allclose(decode(b,U),learn.eval_on(np.split(b,[31,68,80]),learn.columns(U[:,:7]),learn.fourier(grid())),atol=1e-12,rtol=1e-12)
        L,B,Q=matrices(A)
        b=np.random.default_rng(s).normal(size=(98,216))
        y=eval_on(np.split(b,[31,76,88]),B,fourier(grid()))
        np.testing.assert_allclose(np.vstack(project(y,B,fourier(grid()))),b,atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(decode(b,U),decode(b,U,True),atol=1e-12,rtol=1e-12)
        for x in A:wall(x,grid())
    with bank() as Z:
        for x,y in zip(coords(),Z['walls']):np.testing.assert_allclose(wall(x,grid())[...,0],y)
    for m in (grid(),grid(26,18,48)):
        w=np.stack([wall(x,m) for x in held()])
        print('new test',w.shape,w.min(),w.max(),amp(held()).min(),amp(held()).max())
    np.savetxt('held.csv',held(),delimiter=',',fmt='%.17g')
if __name__=='__main__':test()
