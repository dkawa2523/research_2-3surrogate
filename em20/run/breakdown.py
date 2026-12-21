from unknown import *
from make import physical
from solve import checks
a2=dict(np.load('fresh.npz'))
def eval_one(i):
    inp,c,side=setup(i);J,height,L=inp;F=spatial.current(N,J,height)
    w=physical(c+28);r=reverse(w)
    p=data(a2,c);pr=reverse(p)
    def solve0(S):
        E,_=spatial.solve_sigma(F,S,tol=1e-9)
        assert checks(N,J,height,E,S)['res']<1.1e-9
        return power(E,S).ravel()
    u=inflate(L,w);v=inflate(L,r)
    ys=np.stack([solve0(np.where(np.logical_xor(side,np.array(bits)[L//N%3]),v,u))
                    for bits in itertools.product([0,1],repeat=3)])
    b=norm(ys,axis=1)**-2
    opt=(b@ys)/b.sum()
    mean=solve0((u+v)*.5);identified=solve0(inflate(L,(p+pr)*.5));approx=apply(a2,inp,c,'even').ravel()
    risk=lambda y:np.mean(b*norm(ys-y,axis=1)**2)
    errors=np.stack([mean-opt,identified-mean,approx-identified])
    g=(errors@errors.T)*b.mean()
    assert abs(risk(opt)+g.sum()-risk(approx))<1.e-11
    return [i,*map(risk,[opt,mean,identified,approx]),*np.diag(g),g.sum()-np.trace(g)]
if __name__=='__main__':
    with Pool(4) as pp:z=pp.map(eval_one,jobs)
    d=pd.DataFrame(z,columns='i floor mean recovered fast structure inversion numerical cross'.split())
    d.to_csv('breakdown.csv',index=False)
    print(d.iloc[:,1:].mean()*1.e4)
    print('rms',100*np.sqrt(d.iloc[:,1:5].mean()))
    print('means',100*np.sqrt(d.iloc[:,1:5]).mean())
