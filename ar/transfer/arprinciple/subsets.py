"""Interventions on 2D initial shapes. All hold the four volume means."""
import isolate,experiment,inspect
from experiment import *
from isolate import grouped,projector
from scipy.sparse import bmat,csr_matrix
from scipy.sparse.linalg import spsolve
names=['ntu','nt','n','t','u','tu','nu','fromtu','fromt']
def restore(p,m,t,u,navg):
    D,_,W=p.transport(m,t,p.gas)
    ion=p.gas.rates(t)[0]+p.scale*2.05e-13*np.exp(-4.95/t)*u
    M=p.graph(m,p.face(m,D)*m.g,W-m.v*ion)
    V=m.v.ravel()
    A=bmat([[M,csr_matrix(V[:,None])],[csr_matrix(V[None,:]),None]],format='csr')
    rhs=np.r_[(m.v*62.*u*u).ravel(),V.sum()*float(navg)]
    return spsolve(A,rhs)[:-1].reshape(t.shape)
def make():
    l=engine();p=l.ph;m=p.Mesh(18,12,1)
    with bank() as f:
        n,t,h,r=np.exp(f['x']/S).transpose(1,0,2,3);u=h+r
        av=data('mean')['avg'];walls=f['walls']
    np.savez(ROOT/'labels/u.npz',u=u)
    for name in names:
        a=name.removeprefix('from')
        z=np.broadcast_to(av,(9,4,12,18)).copy()
        if 'n' in a:z[:,0]=np.exp(data('n')['n'])
        if 't' in a:z[:,1]=np.exp(data('T')['T']*.5)
        if 'u' in a:
            v=data('u')['u']
            z[:,2:]*=(v/(av[:,2]+av[:,3]))[:,None]
        if name.startswith('from'):
            for i,q in enumerate(z):
                l.update(3.,walls[i,...,None])
                q[0]=restore(p,m,q[1,...,None],(q[2]+q[3])[...,None],av[i,0].item())[...,0]
        print(name,z.min(),np.linalg.norm(z[:,0]-n)/np.linalg.norm(n))
        assert (z>0).all()
        np.testing.assert_allclose(avg(z),av,rtol=1e-10)
        np.savez(ROOT/'labels'/f'part-{name}.npz',avg=av,initial=S*np.log(z))
def run(job, steps=5):
    arm,s=job
    R=projector(grouped(s))
    def proj(y,B,Y):return project(y,[B[0],R.T,*B[2:]],Y)
    ns=vars(experiment).copy()
    def first(a,obs,f,pri):return initial('initFull' if a.startswith('part-') else a,obs,f,pri)
    ns.update(design=grouped,project=proj,initial=first)
    exec(inspect.getsource(experiment.fit).replace("ROOT/'models'","ROOT/'part'"),ns)
    ns['fit']((arm,s,steps))
if __name__=='__main__':
    (ROOT/'part').mkdir(exist_ok=True)
    if sys.argv[1]=='make':make();sys.exit()
    jobs=[(a,s) for s in seeds for a in ['part-'+n for n in names]+['mean','initFull'] if not (ROOT/'part'/f'{a}_{s}.npz').exists()]
    with get_context('fork').Pool(int(sys.argv[1])) as pool:pool.map(run,jobs,chunksize=1)
