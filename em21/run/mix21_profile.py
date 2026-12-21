"""First-order profile response. Only horizontal conductivity and currents are inputs.
The maps in the final loop are for a deliberate ablation, not needed for the profile.
"""
from model import np,ht,dst,geom,om

def forecast(F,G,D,p=1.15,ablation=True):
    n=F.shape[-1]
    k,_,r,*_=geom(n)
    R=-1/(p-1j*(r[:,:,None]**2+k**2)/om)
    def sine(x):
        b=np.zeros_like(x)
        b[:,:,:,1:]=dst(x[:,:,:,1:],axis=-1,type=1,norm='ortho')
        return b
    def response(source):
        return sine(R*sine(ht(source)))
    def center(x):
        return (x+np.roll(x,-1,axis=-1))*.5
    def zsum(x):
        return center(x.sum(axis=(0,1,2)))
    # Horizontal drive F is already divergence free. U is modal in x,y, physical in z.
    U=response(F[:2]); u=ht(U,True)
    W=response(D*u); V=response(G[:2])
    profiles=[.5*p*zsum(abs(U)**2),
        .5*zsum(D*abs(u)**2)+p*zsum((U.conj()*W).real),
        p*zsum(U.conj()*V)]
    if not ablation:return profiles
    # For the counterexample on localized outputs, keep only transverse response.
    # Omitting this projection in profiles above is exact by modal orthogonality with U.
    def perp(X):
        axis=np.stack([np.broadcast_to(k[:,None],r.shape),np.broadcast_to(k,r.shape)])[:,:,:,None]
        q=r**2;q[0,0]=1
        return ht(X-axis*(axis*X).sum(axis=0)/q[:,:,None],True)
    def cells(x):
        return center(sum((s+np.roll(s,-1,axis=1-j))*.5 for j,s in enumerate(x)))
    maps=[.5*p*cells(abs(u)**2),
          cells(.5*D*abs(u)**2+p*(u.conj()*perp(W)).real),
          p*cells(u.conj()*perp(V))]
    for a,b in zip(profiles,maps):np.testing.assert_allclose(a,b.sum((0,1)),atol=2.e-12)
    return profiles,maps
