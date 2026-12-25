"""Counterfactual conditioning of equilibrium coordinates on the nine 2D inputs.

Run with "source env.sh && python inverse.py" in this directory.
All errors and input amplitudes are fractions in the volume-weighted L2 norm.
No 3D labels, new operating conditions, 3D forward solves or fitted models.
The controls iterate two excitation equations alone, or together with the
mean-constrained electron particle balance. Neither solves energy or RF.
"""
import numpy as np
import pandas as pd
from scipy.sparse.linalg import spsolve
from scipy.linalg import null_space
from common import ROOT, engine, bank
from recover import iterate


def trials(mesh):
    z, r = np.indices(mesh.shape[:2])
    patterns = dict(uniform=np.ones_like(z), slow=np.cos(np.pi*(z+.5)/mesh.nz),
                    alternating=(-1.)**(z+r))
    yield 'clean', 0., np.zeros(mesh.shape)
    for pattern, v in patterns.items():
        for eps in (1.e-5, 1.e-4, 1.e-3):
            yield pattern, eps, v[..., None]


def run():
    lab = engine()
    # Set up the same two-group solver, quenching and radiation operator.
    em, F = lab.rs.setup('M', 0., True)
    m, p = em.mesh, lab.ph
    groups = F.__globals__['groups']
    B = lab.media[1]
    c = p.scale * 6.2e-16
    t, V = lab.rt.t, m.v
    w = V / V.sum()
    root = np.sqrt(V.ravel())
    Z = null_space(root[None,:])   # in y=sqrt(V)*n coordinates
    with bank() as z:
        X = np.exp(z['x']/np.array([1,2,1,1])[:,None,None])[...,None]
        walls = z['walls']

    def norm(x):
        return np.sqrt((w*x*x).sum())

    def err(y, ref):
        return norm(y-ref)/norm(ref)

    def change(x, eps, v):
        if eps == 0.:
            return x
        y = x*(1+eps*v*norm(x)/norm(x*v))
        assert np.isclose(err(y, x), eps, rtol=1.e-8, atol=1.e-15)
        return y

    def split(n, T, u):
        # At fixed n, T, u=h+r the h equation is one local elliptic solve.
        S,a,b,ell = p.factors(n,T,u,t)
        A = p.graph(m, t[3]*m.g, p.surface(m,t)+V*(ell+a+b))
        h = spsolve(A, (V*((1-B)*S+b*u)).ravel()).reshape(m.shape)
        return h, u-h

    def direct(n,T):
        D,_,W = p.transport(m,T,p.gas)
        f = p.face(m,D)*m.faces(n)
        y = (m.div(f)+W*n)/V-n*p.gas.rates(T)[0]
        d = p.scale*2.05e-13*n*np.exp(-4.95/T)
        # Negative y has no nonnegative root. Report it, do not clip.
        pos = y >= 0
        u = np.full_like(y, np.nan)
        u[pos] = 2*y[pos]/(d[pos]+np.sqrt(d[pos]**2+4*c*y[pos]))
        return u, np.mean(~pos)

    def two_group(n,T):
        # Hold electron fields fixed. No RF, electron, or heat solves.
        h, r = np.zeros_like(n), np.zeros_like(n)
        for step in range(1,61):
            H,R = groups(m, lab.media, n,T,h,r,1.e-12)
            if step == 1:
                first = H+R
            if step>1 and max(err(H,h),err(R,r)) < 1.e-11:
                return H,R,step,first
            h,r = H,R
        raise RuntimeError("Excited-state subproblem did not converge")

    def electron(T,u,nbar):
        # Solve A n = b, then compare a constrained solve at known mean.
        D,_,W = p.transport(m,T,p.gas)
        k = p.gas.rates(T)[0]+p.scale*2.05e-13*np.exp(-4.95/T)*u
        A = p.graph(m,p.face(m,D)*m.g,W-V*k).toarray()
        b = V*c*u*u
        n = np.linalg.solve(A,b.ravel()).reshape(m.shape)
        KKT = np.block([[A,w.reshape(-1,1)],[w.reshape(1,-1),np.zeros((1,1))]])
        fixed = np.linalg.solve(KKT,np.r_[b.ravel(),nbar])[:-1].reshape(m.shape)
        rescaled = n*(nbar/(w*n).sum())
        L = A/root[:,None]/root[None,:]
        l1,l2 = np.linalg.eigvalsh(L)[:2]
        ll = np.linalg.eigvalsh(Z.T@L@Z)[0]
        return n,fixed,rescaled,l1,l2,ll

    rows, rev, red = [], [], []
    for i,(n,T,h,r) in enumerate(X):
        lab.update(3., walls[i,...,None], F)
        u = h+r
        for pattern,eps,v in trials(m):
            tags = dict(case=i,pattern=pattern,eps=eps)
            if eps in (0.,1.e-4):
                TT = change(T,eps,v)
                for step,N,H,R,lagrange in iterate(lab,em,F,TT,(n*w).sum()):
                    red.append(dict(**tags,step=step,n=err(N,n),h=err(H,h),
                                    r=err(R,r),u=err(H+R,u),lagrange=lagrange))
            for field in (('none',) if not eps else ('n','T')):
                nn = change(n,eps,v) if field=='n' else n
                TT = change(T,eps,v) if field=='T' else T
                U,bad = direct(nn,TT)
                H,R = split(nn,TT,U) if bad==0 else (np.nan,np.nan)
                H0,R0 = split(nn,TT,u)
                HH,RR,steps,first = two_group(nn,TT)
                rows.append(dict(**tags,field=field,
                    direct_u=err(U,u),direct_h=err(H,h),direct_r=err(R,r),
                    no_root_fraction=bad,
                    negative_r_fraction=np.mean(R<0) if bad==0 else np.nan,
                    given_u_h=err(H0,h),given_u_r=err(R0,r),
                    control_u=err(HH+RR,u),control_h=err(HH,h),
                    control_r=err(RR,r),control_steps=steps,first_step_u=err(first,u)))
            for field in (('none',) if not eps else ('u','T')):
                UU = change(u,eps,v) if field=='u' else u
                TT = change(T,eps,v) if field=='T' else T
                raw,fixed,rescaled,l1,l2,ll = electron(TT,UU,(n*w).sum())
                rev.append(dict(**tags,field=field,free_n=err(raw,n),
                    mean_constrained_n=err(fixed,n),rescaled_n=err(rescaled,n),
                    negative_n_fraction=np.mean(raw<0),lambda1=l1,lambda2=l2,
                    lambda_constrained=ll,lambda_ratio=l2/l1))
    for fname,records in [('inverse',rows),('inverse_reverse',rev)]:
        df = pd.DataFrame(records)
        df.to_csv(ROOT/(fname+'.csv'),index=False,float_format='%.12g')
        clean = df[df.pattern=='clean']
        keys = (['direct_u','direct_h','direct_r','control_u','control_h','control_r']
                if fname=='inverse' else ['free_n','mean_constrained_n'])
        assert len(clean)==9 and np.isfinite(clean[keys].to_numpy()).all()
        assert clean[keys].to_numpy().max() < 1.e-8
        print(fname,'maximum clean relative errors',clean[keys].max().to_dict())
        print(df[df.eps.isin([0.,1.e-4,1.e-3])].drop(columns='case')
              .groupby(['field','pattern','eps']).mean().to_string(float_format='%.6g'))
    df = pd.DataFrame(red)
    final = df[(df.pattern=='clean') & (df.step==22)][['n','h','r','u']]
    assert len(final)==9 and final.to_numpy().max()<1.e-8
    df.to_csv(ROOT/'inverse_temperature.csv',index=False,float_format='%.12g')
    print('T and mean n, maximum clean relative errors',final.max().to_dict())
    print(df[df.step.isin([1,3,5,10,22])].groupby(['pattern','step'])
          [['n','h','r','u']].mean().to_string(float_format='%.6g'))


if __name__=='__main__':
    run()
