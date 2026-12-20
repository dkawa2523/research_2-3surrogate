"""Check an algebraic implementation of the same projector, with O(18*96*48) residual."""
from compact13 import simple,imax,eye,mu,N,W,B,q,nnls,pack,col,un,ns,Path,pd,np,material,archive,depthlist
from physics import qall,ls,V,s,P
def subspace():
    H=(V/s[:,None])@(qall[:,None]/(1+ls[:,None]/np.geomspace(.01,1.e8,100)))
    return np.ascontiguousarray(np.linalg.svd(H,full_matrices=False)[0][:,:18])
U=subspace()
def encode(Y,b=None):
    '''Y is a raw 48 by 96 temperature array. With b=None store once for every future b.'''
    t=(Y@W[:,:2]).T.copy()
    m=t[0]/q[0];u=t[1]/q[1]
    a0=max(1.e-8,(m[0]-u[0])/(mu*(m@u)))
    e=Y-(Y@U)@U.T
    power=e.ravel()@e.ravel()
    c,z=col if (e[1:].ravel()@e[:-1].ravel())>.5*power else un
    if power<1.e-17:power=0.
    eta=c*np.sqrt(power)
    X=np.empty((N+16,16));h=np.empty(N+16)
    X[:N]=m[imax]@(t[1,:,None]*B)
    h[:N]=(q[1]*m-t[1])/mu
    X[N:]=(eta/a0)*eye
    h[N:]=eta
    if b is not None:
        R=m[:-1]-m[1:]
        if (b+1)*power*z[b]<(a0*t[1,b]*np.partition(R,23)[23])**2:
            X[b]*=np.sqrt(b+1.)
            h[b]*=np.sqrt(b+1.)
    return pack(m,nnls(X,h)[0])
def run():
    assert np.max(abs(P-(np.eye(96)-U@U.T)))<1e-12
    d=pd.read_csv('data/compkey.csv');data=Path('data/compact.bin').read_bytes()
    errors=[];Ys=[]
    for j,g in d.groupby('row'):
        a=g.iloc[0];seed=int(a.seed)
        mat=material(seed,a.family)
        Y=archive(seed,a.noise,a['mode'],profile='outer',mat=mat)[0]
        Ys.append(Y)
        for i,b,ix in [(g.index[0],None,1)]+[(i,int(v.b),2) for i,v in g.iterrows()]:
            l=(i*6+ix)*256
            x=encode(Y,b);w=data[l:l+256]
            if x!=w:errors.append(np.max(abs(np.frombuffer(x,'<f4')-np.frombuffer(w,'<f4'))))
    print('byte differences',len(errors),'max',max(errors or [0]),flush=True)
    times=[];rng=np.random.default_rng(445)
    fun=[lambda y,b:simple(y,None,7,False),lambda y,b:simple(y,b,7,False),lambda y,b:encode(y),encode]
    for rep in range(4):
        for j,Y in enumerate(Ys):
            b=int(rng.choice(depthlist))
            for ix in rng.permutation(len(fun)):
                t=ns();fun[ix](Y,b);elapsed=ns()-t
                times.append([rep,j,['base7','baseB7','fast1','knownFast1'][ix],elapsed/1.e3])
    u=pd.DataFrame(times,columns='rep row method us'.split())
    u.to_csv('data/fast_time.csv',index=False)
    print(u.groupby('method').us.quantile([.5,.9]).unstack())
if __name__=='__main__':run()
