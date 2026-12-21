from basis import *
from scipy.sparse.linalg import norm as spnorm
from pathlib import Path
import pandas as pd,hashlib
for line in Path('pre.sha').read_text().splitlines():
    digest,f=line.split()
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest
pre=pd.read_csv('pre.csv',float_precision='round_trip')
bag=dict(np.load('pre.npz'))
def case(sp,r):
    m,c=drives[r.case]
    ms=list(range(-r.M,r.M+1))
    L=block_diag([sp.stiffness(i)+a0*sp.multiply(i,i,sp.A) for i in ms],format='csr')
    def block(i,j):
        if i-j==m: return b0*c*sp.multiply(i,j,sp.templates[r.d])
        if j-i==m: return b0*c.conjugate()*sp.multiply(i,j,sp.templates[r.d])
        return None
    D=bmat([[block(i,j) for j in ms] for i in ms],format='csr')
    assert spnorm(D-D.conjugate().T)/spnorm(D)<1e-11
    f=np.zeros((len(ms),sp.N),complex)
    f[r.M]=sp.F
    base=np.zeros_like(f); base[r.M]=bag[r.idx+'base']
    first=np.zeros_like(f);first[r.M+m]=bag[r.idx];first[r.M-m]=sp.conjugate(bag[r.idx])
    assert np.linalg.norm(D@base.ravel()+L@first.ravel())<1e-10
    half=lambda u:sum(np.sinc(i/2)*sp.axial(i,x) for i,x in zip(ms,u)).real
    rows=[]
    for eta in (amplitudes if r.M==5 else [.25]):
        op=L+eta*D
        sol=spsolve(op,f.ravel())
        residual=np.linalg.norm(op@sol-f.ravel())/np.linalg.norm(f)
        u=sol.reshape(f.shape)
        symmetry=max(np.linalg.norm(sp.conjugate(x)-y) for x,y in zip(u,u[::-1]))/np.linalg.norm(u)
        assert residual<1e-10 and symmetry<1e-10
        Q=np.vdot(f,u).real
        z=eta**2*r.q2
        assert r.q0+z-1e-12<Q<r.q0+z/(1-(eta*r.limit)**2)+1e-12
        rows.append(dict(idx=r.idx,L=r.L,K=r.K,M=r.M,d=r.d,case=r.case,eta=eta,
              Q=Q,Q0=r.q0,flow=abs(Q/r.q0-1),pressure=abs(r.q0/Q-1),
              half=abs(half(u)/r.q0-1),fraction=abs(half(u)/Q-1),
              velocity=np.linalg.norm(u-base)/np.linalg.norm(u),
              err_u=np.linalg.norm(u-base-eta*first)/np.linalg.norm(u),
              err_Q=abs((r.q0+z)/Q-1),limit=z/(1-(eta*r.limit)**2),
              residual=residual,conjugacy=symmetry,divBasis=sp.divmax))
    return rows
if __name__=='__main__':
    rows=[]
    for L,K,M in configs:
        sp=Space(L,K)
        for r in pre[pre.M==M].itertuples(index=False):rows.extend(case(sp,r))
    t=pd.DataFrame(rows)
    t.to_csv('out.csv',index=False)
    print(t[['residual','conjugacy','divBasis']].max())
