"""NL46. Same data and 4-current algorithm as NL45, anisotropic prediction grids."""
from turn45 import *
from scipy.interpolate import RegularGridInterpolator
from predict43 import Modal,Local,Mesh
from energy import Audit
from types import FunctionType
import design,sys
G={
    'F':(18,12,32,6,5),
    'Z':(18,15,32,6,5),
    'R':(22,12,32,6,5),
    'T':(18,12,40,6,5),
    'X':(22,15,40,7,6),
    'G':(18,15,32,7,6),
    'D':(18,12,32,7,6),
    'B':(20,15,32,6,5),
    'Y':(18,18,32,6,5),
}
design.grids.update(G)
def remap(x,ma):
    a=op('ax').mesh
    if (a.nr,a.nz)==(ma.nr,ma.nz):return x
    f=RegularGridInterpolator((a.z,a.r),x[...,0].T.swapaxes(0,1))
    z=np.clip(ma.z[:,None],a.z.min(),a.z.max());r=np.clip(ma.r[None,:],a.r.min(),a.r.max())
    return f((z,r)).transpose(2,0,1)[...,None]
class Lift(Audit):
    def __init__(self,x,t,steps,grid,ma):
        self.steps=steps
        self.op=Modal(0,grid=grid,record=x[:3],skip=True,known=gas)
        m=self.op.m
        mm=2*np.sin(pi*np.arange(m.nt//2+1)/m.nt)*m.nt/(2*pi)
        b=self.b=Local(ma,x,t).maps(mm)
        yn=b.factors[0].solve(np.r_[np.zeros(b.N),(x[2]*ma.v).ravel()/(e*scale),np.zeros(b.N)])[:b.N].reshape(ma.shape)
        self.eta=(yn*ma.v).sum()/(x[0]*ma.v).sum()
        self.x0=np.broadcast_to(b.x.reshape(3,m.nz,m.nr,1),(3,*m.shape))
        self.t=Local(m,np.broadcast_to(x,(4,*m.shape)),t);self.diagnostics=[]
def setup(l,i,mode,g,steps):
    t0=process_time();raw=np.load(f'ax/{l}{i if i<2 else 0}.npz');x=raw['R'][0];cost=raw['C'][0]
    lib=[A,B][l]
    if mode=='low':
        lo,hi=allowed(l,x);b=(lo+hi)*.5
        q=lib.qof(x,b);assert q.min()>-5
        q=q.clip(min=0);hi=synthetic(l,b,q)
    elif i==2:
        r=np.load(f"prior/third/p{l}.npz");hi=r["hi"];cost=r["rawcost"].item()
        b=reciprocal.beta([hi,x])[0]
        q=lib.qof(hi,b).clip(min=0)
    else:
        r=np.load(['twins','confirm'][l]+'/rec%.2f.npz'%lib.Bpair[i])
        hi=r['X'][0];cost+=r['cpu'][0]
        b=reciprocal.beta([hi,x])[0]
        q=lib.qof(hi,b).clip(min=0)
    ma=Mesh(*G[g][:2],1)
    rec=remap(np.concatenate([hi,q[None]],axis=0),ma)
    cls=lambda *args:Lift(*args,g,ma)
    build=FunctionType(implicit.__code__,dict(implicit.__globals__,Audit=cls))
    sol,t,_=build([rec[:4]],b,lambda y:rt.symbol(y,l),0.,rec[-1],steps=steps,w=3)
    return sol,t,cost,process_time()-t0
def job(args):
    l,i,mode,g,steps=args
    runner44.families=devices
    sol,t,cost,setup_time=setup(*args)
    Y=[];E=[];tm=[];start=process_time()
    J=[0,2,4,1]
    for k in J:
        tic=process_time();runs=[solvepair(sol,t,j,curr[k]) for j in ids]
        v,z,f=zip(*runs);Y.append(v);E.append(z);tm.append(process_time()-tic)
    V=np.full((4,2,5,9),np.nan);V[:,:,J]=np.array(Y).transpose(1,2,0,3)
    R=np.array([roots(V,K) for K in subsets[:2]])
    decision=process_time()-start-sum(tm)
    cpu=np.array([cost+setup_time+sum(tm[:n])+decision for n in [3,4]])
    print(args,'acq',round(cost,3),'setup',round(setup_time,3),'CPU',np.round(cpu,3),'E',np.max(np.abs(np.array(E)[..., :3]),axis=(0,1,2)),flush=True)
    np.savez(f'subbudget/{mode}{l}{i}_{g}{steps}.npz',R=R,V=V,E=E,tm=tm,cost=cost,setup=setup_time,cpu=cpu,decision=decision)
if __name__=='__main__':
    todo=[]
    for arg in sys.argv[1:]:
        grid=arg.split(':')[0]
        combo=list(product(range(2),range(2),['low','near']))+[(l,2,'near') for l in range(2)]
        if arg.endswith(':extra'):combo=combo[-2:]
        for l,i,m in combo:todo.append((l,i,m,grid[0],int(grid[1:])))
    with Pool(2,maxtasksperchild=1) as p:p.map(job,todo,chunksize=1)
