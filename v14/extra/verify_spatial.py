"""Independent sparse finite-volume checks of the layered benchmark; no fitting."""
from pathlib import Path
import json, sys
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'pack'))
from heat import direct, full, norm, np
from study import material_case
from targets13 import rect, polygon
from scipy.sparse import coo_matrix, diags, kron
from scipy.sparse.linalg import cg

def graph(n, edges):
    # Sum conservative fluxes across each undirected face.
    u, v, g = [np.asarray(t) for t in zip(*edges)]
    return coo_matrix((np.r_[g,g,-g,-g],(np.r_[u,v,u,v],np.r_[u,v,v,u])),
                      shape=(n,n)).tocsr()

def solve(mat, lap, weight, q, b):
    m, a = mat
    nz = len(m)
    K = graph(nz, [(i, i+1, 1/(m[i]-m[i+1])) for i in range(nz-1)])
    K[-1,-1] += 1/m[-1]
    A = kron(K, diags(weight),format='csr') + kron(diags(a),lap,format='csr')
    rhs = np.zeros((nz,len(q)))
    rhs[b] = q*weight
    rhs = rhs.ravel()
    # Solve the full 3D stencil directly in cell coordinates, with diagonal scaling.
    x, info = cg(A,rhs,M=diags(1/A.diagonal(),format='csr'),rtol=2e-11,maxiter=20000)
    resid = norm(A@x-rhs)/norm(rhs)
    T = x.reshape(nz,-1)
    balance = abs(T[-1]@weight/m[-1] / rhs.sum() - 1.)
    assert info == 0 and max(resid,balance) < 2e-9 and T.min() > 0
    return T,dict(cells=len(x),rel_residual=resid,rel_heat_imbalance=balance)

def cartesian(mat,b,irregular):
    if irregular:
        lam,h,V,mask = polygon(2)
        width,height = 2.17,1.52
        ref = (direct(*mat,lam,b)*(h@V))@V.T
    else:
        lam,h = rect(0)
        mask = np.ones_like(h,dtype=bool)
        width,height = 1.7,1.21
        ref = full(mat,lam,h,b)
    nx,ny = mask.shape
    cells = {tuple(x):i for i,x in enumerate(np.argwhere(mask))}
    edges = []
    for (i,j),p in cells.items():
        for nb,d in [((i+1,j),width/nx),((i,j+1),height/ny)]:
            if nb in cells:
                edges.append((p,cells[nb],1/d**2))
    n = len(cells)
    T,info = solve(mat,graph(n,edges),np.ones(n),h.ravel(),b)
    info.update(rel_L2=norm(T-ref)/norm(ref),rel_max=abs(T-ref).max()/ref.max())
    assert info['rel_L2'] < 2e-9
    return info

def cylinder(mat,n):
    # Cell volume is proportional to r. Face weights include the same radial measure.
    k = 2*n
    h = 1/n
    dphi = 2*np.pi/k
    r = np.repeat((np.arange(n)+.5)*h,k)
    theta = np.tile((np.arange(k)+.5)*dphi,n)
    uniform = .05 + (r>.65)
    sector = uniform*(1+.9*np.cos(3*theta))
    norms = lambda x:norm(x*np.sqrt(r))
    X, Z, checks = [], [], []
    for ratio in [1.,4.]:
        edges = []
        for p in range(n*k):
            i,j = divmod(p,k)
            if i<n-1:
                edges.append((p,p+k,(i+1)*h/h**2))
            edges.append((p,i*k+(j+1)%k,ratio/(r[p]*dphi**2)))
        L = graph(n*k,edges)
        for src,store in [(uniform,X),(sector,Z)]:
            T,row = solve(mat,L,r,src,0)
            store.append(T)
            checks.append(row)
    axis = norms(X[0]-X[1])/norms(X[0])
    diff = norms(Z[0]-Z[1])
    bound = diff/(norms(Z[0])+norms(Z[1]))
    assert axis < 1e-9 and bound > .01
    return dict(nr=n,ntheta=k,cells=checks[0]['cells'],
                max_rel_residual=max(row['rel_residual'] for row in checks),
                max_rel_heat_imbalance=max(row['rel_heat_imbalance'] for row in checks),
                axisym_rel_L2=axis,nonaxisym_rel_L2_vs_isotropic=diff/norms(Z[0]),
                unavoidable_worst_relative_L2=bound)

if __name__=='__main__':
    mat = material_case(8305,'unseen')
    out = dict(seed=8305,family='unseen',cartesian_depth=46)
    for name,irr in [('rectangle0',False),('polygon2',True)]:
        out[name] = cartesian(mat,46,irr)
        print(name,out[name],flush=True)
    for n in [20,40]:
        out[f'polar{n}'] = cylinder(mat,n)
        print(n,out[f'polar{n}'],flush=True)
    (here/'spatial_checks.json').write_text(json.dumps(out,indent=2)+'\n')
