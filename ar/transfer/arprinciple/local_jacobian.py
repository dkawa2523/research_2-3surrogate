"""Local stability of the 2D conditional particle/excitation sweep at fixed T.

Run after source env.sh. Only the nine 2D equilibria and known physics enter.
The contrast condition uses the same true scalar on both sides of the test.
This is a local diagnostic of the unaccelerated subproblem, not the 3D fit.
"""
import numpy as np
import pandas as pd
from common import ROOT,engine,bank


def run():
    lab = engine()
    em,F = lab.rs.setup('M',0.,True)
    m,p = em.mesh,lab.ph
    t,B,c = lab.rt.t,lab.media[1],lab.ph.scale*6.2e-16
    V = m.v.ravel()
    w = V/V.sum()
    N = len(V)
    sqrtV = np.sqrt(V)
    weight = np.tile(sqrtV,2)
    methods = {'free':None,'mean':w,
               'contrast':w*np.broadcast_to(np.cos(np.pi*m.z/.1)[:,None,None],m.shape).ravel()}
    groups = F.__globals__['groups']
    op = groups.__globals__['operator'](m,lab.media[0])
    # Includes direct-flight radiation and prescribed quenching of r.
    rad = np.column_stack([op.net(x.reshape(m.shape)).ravel() for x in np.eye(N)])
    np.testing.assert_allclose(V[:,None]*rad,(V[:,None]*rad).T,atol=1.e-12)
    with bank() as z:
        X = np.exp(z['x']/np.array([1,2,1,1])[:,None,None])[...,None]
        walls = z['walls']

    def sweep(h,r,v):
        # Finite-difference test by the actual nonlinear particle and group solves.
        u = h+r
        A = particle(u)
        rhs = V*c*u.ravel()**2
        if v is None:
            y = np.linalg.solve(A,rhs)
        else:
            kkt = np.block([[A,v[:,None]],[v[None,:],np.zeros((1,1))]])
            y = np.linalg.solve(kkt,np.r_[rhs,v@n.ravel()])[:-1]
        H,R = groups(m,lab.media,y.reshape(m.shape),T,h,r,1.e-13)
        return np.stack([H,R]).ravel()

    def linearized(G):
        # G = dn/du. The h solve uses old r. The r solve uses new h.
        # ell(n,T,u) = n*d(T)+2*c*u. a and b are proportional to n.
        H = V[:,None]*h_n.ravel()[:,None]*G-np.diag(V*2*c*h.ravel())
        R = V[:,None]*r_n.ravel()[:,None]*G-np.diag(V*2*c*r.ravel())
        dH = np.linalg.solve(Mh,np.hstack([H,H+np.diag(V*b.ravel())]))
        dR = np.linalg.solve(Mr,np.hstack([R,R])+V[:,None]*a.ravel()[:,None]*dH)
        return np.vstack([dH,dR])

    def particle(u):
        k = iz+ks*u
        return p.graph(m,p.face(m,D)*m.g,W-m.v*k).toarray()

    rng = np.random.default_rng(839)
    from critical import crossing
    critical=[]
    rows = []
    for i,(n,T,h,r) in enumerate(X):
        lab.update(3.,walls[i,...,None],F)
        u = h+r
        D,_,W = p.transport(m,T,p.gas)
        iz,ex = p.gas.rates(T)
        ks = p.scale*2.05e-13*np.exp(-4.95/T)
        A = particle(u)
        G = np.linalg.solve(A,np.diag(V*(2*c*u+ks*n).ravel()))
        eig,vec = np.linalg.eigh(A/sqrtV[:,None]/sqrtV[None,:])
        assert eig[0]>0
        _,a,b,ell = p.factors(n,T,u,t)
        Mh = p.graph(m,t[3]*m.g,p.surface(m,t)+m.v*(ell+a)).toarray()
        Mr = p.graph(m,t[3]*m.g,p.surface(m,t)+m.v*(ell+b)).toarray()+V[:,None]*rad
        h_n = (1-B)*ex+(b*r-(ell-2*c*u+a)*h)/n
        r_n = B*ex+(a*h-(ell-2*c*u+b)*r)/n
        direction = rng.normal(size=(2,*m.shape))
        step = 1.e-5
        plus = h+step*direction[0],r+step*direction[1]
        minus = h-step*direction[0],r-step*direction[1]
        Jfree = linearized(G)
        critical.extend(crossing(i,A,G,linearized,w,methods["contrast"],Jfree))
        for method,v in methods.items():
            row = dict(case=i,method=method,lambda1=eig[0],lambda2=eig[1])
            if v is None:
                J = Jfree
            else:
                # Eliminate the scalar Lagrange multiplier by a rank-one update.
                Av = np.linalg.solve(A,v)
                constrained = G-np.outer(Av,v@G)/(v@Av)
                J = linearized(constrained)
                q = v/sqrtV
                overlap = (vec[:,0]@q)**2
                sv = np.linalg.svd(Jfree-J,compute_uv=False)
                row.update(overlap2=overlap/(q@q),
                           inverse_weight=overlap/eig[0]/(v@Av),
                           diff_sigma1=sv[0],diff_sigma2=sv[1],
                           diff_ratio=sv[1]/sv[0])
            eigJ = np.sort(np.abs(np.linalg.eigvals(J)))[::-1]
            normJ = np.linalg.svd(weight[:,None]*J/weight[None,:],compute_uv=False)[0]
            actual = (sweep(*plus,v)-sweep(*minus,v))/(2*step)
            expected = J@direction.ravel()
            fd = np.linalg.norm(actual-expected)/np.linalg.norm(actual)
            residual = np.linalg.norm(sweep(h,r,v)-np.r_[h.ravel(),r.ravel()])
            row.update(rho=eigJ[0],rho2=eigJ[1],unstable=int(sum(eigJ>1)),
                       weighted_norm=normJ,fd_relative=fd,fixed_error=residual)
            rows.append(row)
    pd.DataFrame(critical).to_csv(ROOT/"critical.csv",index=False)
    result = pd.DataFrame(rows)
    print(result.groupby('method').agg(['min','max']).T.to_string(float_format='%.8g'))
    assert result.fd_relative.max()<1.e-6 and result.fixed_error.max()<1.e-6
    assert result.diff_ratio.max()<1.e-10
    result.to_csv(ROOT/'local_jacobian.csv',index=False,float_format='%.13g')


if __name__=='__main__':
    run()
