"""Angular blocks of the same fixed-T sweep at the nine axisymmetric states.
Uses the actual 32-angle 3D radiation operator and finite-volume conductances.
No 3D reference or fitted model is read. Only m=0 can see the global n mean.
"""
import numpy as np
import pandas as pd
from common import ROOT,engine,bank


def run():
    lab = engine()
    em,F = lab.rs.setup('M',0.,False)
    mesh,p = em.mesh,lab.ph
    m = p.Mesh(mesh.nr,mesh.nz,1)
    t,B,c = lab.rt.t,lab.media[1],lab.ph.scale*6.2e-16
    V = m.v.ravel()
    w = V/V.sum()
    N = len(V)
    root = np.sqrt(V)
    weight = np.tile(root,2)
    groups = F.__globals__['groups']
    op = groups.__globals__['operator'](mesh,lab.media[0])
    # A delta in angular cell 0 probes all Fourier multipliers at once.
    delta = np.eye(mesh.nt)[0]
    rad = np.stack([np.fft.rfft(op.net(x.reshape(m.shape)*delta),axis=-1)
                    .reshape(N,-1) for x in np.eye(N)],axis=1)
    assert abs(rad.imag).max()<1.e-7
    rad = rad.real
    # Verify the operator action against a 3D random field with all harmonics.
    rng = np.random.default_rng(49)
    f = rng.normal(size=mesh.shape)
    exact = op.net(f)
    predicted = np.fft.irfft(np.einsum('ijk,jk->ik',rad,
                             np.fft.rfft(f.reshape(N,-1))),axis=-1).reshape(mesh.shape)
    rad_error = np.linalg.norm(predicted-exact)/np.linalg.norm(exact)
    print('radiation relative check',rad_error,flush=True)
    assert rad_error<1.e-11
    with bank() as z:
        X = np.exp(z['x']/np.array([1,2,1,1])[:,None,None])[...,None]
        walls = z['walls']
    rows = []
    for i,(n,T,h,r) in enumerate(X):
        lab.update(3.,walls[i,...,None],F)
        u = h+r
        D,_,W = p.transport(m,T,p.gas)
        iz,ex = p.gas.rates(T)
        ks = p.scale*2.05e-13*np.exp(-4.95/T)
        A0 = p.graph(m,p.face(m,D)*m.g,W-m.v*(iz+ks*u)).toarray()
        src = np.diag(V*(2*c*u+ks*n).ravel())
        _,a,b,ell = p.factors(n,T,u,t)
        Mh = p.graph(m,t[3]*m.g,p.surface(m,t)+m.v*(ell+a)).toarray()
        Mr = p.graph(m,t[3]*m.g,p.surface(m,t)+m.v*(ell+b)).toarray()
        h_n = (1-B)*ex+(b*r-(ell-2*c*u+a)*h)/n
        r_n = B*ex+(a*h-(ell-2*c*u+b)*r)/n
        for mode in range(mesh.nt//2+1):
            dtheta = 2*np.pi/mesh.nt
            mu = 2*np.sin(mode*dtheta/2)/dtheta
            angular = V*(mu/np.tile(m.r,m.nz))**2
            A = A0+np.diag(angular*D.ravel())
            l1 = np.linalg.eigvalsh(A/root[:,None]/root[None,:])[0]
            Lh = Mh+np.diag(t[3]*angular)
            Lr = Mr+np.diag(t[3]*angular)+V[:,None]*rad[...,mode]
            G = np.linalg.solve(A,src)
            for mean in ([False,True] if mode==0 else [False]):
                if mean:
                    Aw = np.linalg.solve(A,w)
                    G = G-np.outer(Aw,w@G)/(w@Aw)
                H = V[:,None]*h_n.ravel()[:,None]*G-np.diag(V*2*c*h.ravel())
                R = V[:,None]*r_n.ravel()[:,None]*G-np.diag(V*2*c*r.ravel())
                dH = np.linalg.solve(Lh,np.hstack([H,H+np.diag(V*b.ravel())]))
                dR = np.linalg.solve(Lr,np.hstack([R,R])+V[:,None]*a.ravel()[:,None]*dH)
                J = np.vstack([dH,dR])
                eigJ = np.abs(np.linalg.eigvals(J))
                norm = np.linalg.svd(weight[:,None]*J/weight[None,:],compute_uv=False)[0]
                rows.append(dict(case=i,mode=mode,mean_constraint=mean,lambda1=l1,
                    rho=eigJ.max(),unstable=int(sum(eigJ>1)),weighted_norm=norm,
                    rad_error=rad_error))
        print('case',i,'radii',np.round([x['rho'] for x in rows[-18:]],5),flush=True)
    result = pd.DataFrame(rows)
    print(result.groupby(['mode','mean_constraint'])[['rho','weighted_norm','lambda1']]
          .agg(['min','max']).to_string(float_format='%.6g'))
    result.to_csv(ROOT/'azimuth.csv',index=False,float_format='%.13g')


if __name__=='__main__':
    run()
