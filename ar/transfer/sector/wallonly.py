"""Post hoc mechanism control. Freeze source and transport at central 2D equilibrium.
Solve ONLY scalar diffusion with the same variable wall sink on the M grid.
A paired, third-order, 2D Fourier calculation is also provided.
"""
from sector import *
from common import bank
from scipy.sparse.linalg import cg, spsolve
from scipy.constants import e,u,k
def main():
    l=engine();p=l.ph;m=p.Mesh(18,12,32);m0=p.Mesh(18,12,1)
    z=np.exp(bank()['x'][1]/np.array([1,2,1,1])[:,None,None])[...,None]
    n0,T,h,r=z
    l.update(3.,np.full(m0.shape,.32))
    d,_,w0=p.transport(m0,T,p.gas)
    src=p.rates(p.gas,T,n0,h+r)[0]
    L=p.graph(m0,p.face(m0,d)*m0.g,w0)
    assert np.max(abs(spsolve(L,(m0.v*src).ravel())-n0.ravel()))<1e-8
    def expand(t):return np.broadcast_to(t,m.shape)
    D=expand(d);Te=expand(T)
    def obs(n,j,s,t,label):
        j=j[-1];a=m.area
        return dict(t=t,sign=s,stage=label,flux=(a*j).sum()*1.e17,nbar=1.e17*(n*m.v).sum()/m.vol,Jrms=np.sqrt((a*(j-j.mean(axis=-1,keepdims=True))**2).sum()/a.sum())/((a*j).sum()/a.sum()))
    rows=[]
    for s in (1,-1):
        w=make(s,1,m)
        speed=np.sqrt(e*Te/(39.948*u))
        res=.5*m.dz/D
        # coefficient expansion of a(w)=v*w/(1+v*w*res)
        aa=[speed*.32/(1+.32*speed*res)]
        aa.append(speed*(w-.32)/(1+.32*speed*res)**2)
        N=[expand(n0)];J=[N[0]*aa[0]]
        for i in range(1,4):
            if i>1:aa.append(-aa[-1]*res*speed*(w-.32)/(1+.32*speed*res))
            rhs=sum(aa[b]*N[i-b] for b in range(1,i+1))
            b0=np.fft.rfft(-rhs*expand(m0.wallz),axis=-1)
            dt=2*np.pi/m.nt
            for j in range(m.nt//2+1):
                diag=w0+m0.v*d*(2*np.sin(j*dt/2)/dt/m0.r[None,:,None])**2
                M=p.graph(m0,p.face(m0,d)*m0.g,diag)
                b0[...,j]=spsolve(M,b0[...,j].ravel()).reshape(d.shape[:2])
            N.append(np.fft.irfft(b0,axis=-1));J.append(rhs+N[-1]*aa[0])
        for t in (1.,.5,.25,.125):
            w=make(s,t,m)
            l.update(3.,w);_,_,W=p.transport(m,Te,p.gas)
            mat=p.graph(m,p.face(m,D)*m.g,W)
            n,idx=cg(mat,(m.v*expand(src)).ravel(),rtol=1.e-12,atol=0,maxiter=5000)
            assert idx==0
            n=n.reshape(m.shape)
            rows.append(obs(n,gamma(n,Te,w),s,t,'wall'))
            for j in [1,2,3]:
                rows.append(obs(sum(t**i*N[i] for i in range(j+1)),sum(t**i*J[i] for i in range(j+1)),s,t,f'order{j}'))
    with open(HERE/'wallonly.csv','w') as f:
        c=csv.DictWriter(f,fieldnames=rows[0].keys());c.writeheader();c.writerows(rows)
    for q in ('order1','order2','order3','wall'):
        a,b=[row for row in rows if row['stage']==q and row['t']==1.]
        print(q,'Delta U pp',100*(a['Jrms']-b['Jrms']),'Delta n %',200*(a['nbar']-b['nbar'])/(a['nbar']+b['nbar']),'Delta rate %',200*(a['flux']-b['flux'])/(a['flux']+b['flux']))
if __name__=='__main__':main()
