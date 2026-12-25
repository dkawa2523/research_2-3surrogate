"""Post hoc stronger classical comparator. Solve mixed quartic odd-sector coefficients in pairs.
No new fitted weights. No access to validation fields here."""
from plans import *
def compute():
    F,m=setup();Y=modes(m)[:4];C=base();X=expand(C[0],Y)
    tic=time.process_time()
    stat=np.load(ROOT/'models/high.npz')['stats'][-1]; count=int(stat[1]);start=stat[2]
    def res(y,z=np.zeros(5)):
        nonlocal count
        count+=1
        return decomp(F(y,z,2e-12),Y)[[1,3]]
    r0=res(X)
    shape=r0.shape
    def field(t):
        v=np.zeros_like(C[0]);v[[1,3]]=t.reshape(shape)
        return expand(v,Y)
    def mv(z):
        if not np.any(z):return z
        h=3e-5/abs(z).max()
        return -((res(X+h*field(z))-r0)/h).ravel()
    def derivative(a):
        v1,v2,v3=[expand(np.tensordot(poly(a,terms(5,j))[0],C[j],axes=1),Y) for j in [1,2,3]]
        def h(t):return res(X+t*v1+t*t*v2+t**3*v3,a*t)
        d=.036
        b=(h(d)+h(-d)-4*(h(d/2)+h(-d/2))+6*r0).ravel()/(1.5*d**4)
        x,flag=gmres(LinearOperator((b.size,b.size),matvec=mv,dtype=float),b,rtol=4.e-5,maxiter=3,restart=28)
        assert flag==0
        return x.reshape(shape)
    co=[];logs=[];ix=[]
    for a,b in [(4,0),(4,1),(3,0),(3,1),(2,0),(2,1)]:
        e,f=np.eye(5)[[a,b]]
        # projection to odd azimuthal modes annihilates even powers of e.
        c=derivative(e+f)
        r=derivative(e+.5*f)*2
        v=(c-r)/.75;u=c-v
        co.extend([u,v]);ix.extend([[a,a,a,b],[a,b,b,b]])
        logs.append([a,b,count,start+time.process_time()-tic])
        print(logs[-1],abs(u).max(),abs(v).max(),flush=True)
    np.savez(ROOT/'models/matched.npz',stats=logs,co=co,ix=ix)
def calc(A):
    y=taylor(A,5)
    data=np.load(ROOT/'models/matched.npz')
    for i,(_,__,count,train) in enumerate(data['stats'],1):
        if count>1320:break
        tic=time.process_time()
        idx=[tuple(t) for t in data['ix'][:2*i]]
        X=taylor(A,5)
        d=(poly(A,idx)@data['co'][:2*i].reshape(len(idx),-1)).reshape(len(A),2,-1)
        X+=(d.transpose(0,2,1)@periodic(grid())[[1,3]]).reshape(X.shape)
        N=np.exp(X[:,0]);T=np.exp(.5*X[:,1]);v=read_n(N)
        cost=train+(time.process_time()-tic)+float(bank()['cpu'])
        yield i,int(count),cost,N
if __name__=='__main__':compute()
