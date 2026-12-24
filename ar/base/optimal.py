"""Discrete exact designs, 9 unique runs on a five-level cube. No PDE calls.
D and I use a 15-column quadratic, with prior precision .01 I.
D9 uses a saturated additive quadratic with no prior.
All criteria are maximized. A point-exchange optimum need not be global.
"""
from itertools import product, combinations
from time import process_time
import numpy as np


def features(x, full=True):
    """Products of normalized Legendre polynomials, uniform cube measure."""
    x = np.asarray(x, dtype=float)
    a = np.c_[np.ones(len(x)), np.sqrt(3)*x, np.sqrt(5)*(3*x*x-1)/2]
    if full:
        b = [3*x[:, i]*x[:, j] for i, j in combinations(range(4), 2)]
        a = np.column_stack([a, *b])
    return a


def _start(X):
    # Greedy pivoted orthogonalization gives an independent first design.
    B = X.copy()
    out = []
    for _ in range(9):
        norms = np.sum(B*B, axis=1)
        i = np.argmax(norms.round(11))
        u = B[i]/np.sqrt(norms[i])
        B -= (B@u)[:, None]*u
        out.append(i)
    return np.array(out)


def _score(X, ids, kind):
    """Return objective and all exact one-for-one exchange gains."""
    A = X[ids]
    if kind == 'D9':
        # Saturation means the determinant ratio is the squared pivot.
        gain = 2*np.log(np.maximum(np.abs(X@np.linalg.inv(A)), np.finfo(float).tiny))
        val = 2*np.linalg.slogdet(A)[1]
    else:
        # Remove one row, then compare the improvement from putting each
        # candidate back with that from reinstating the original row.
        K = A@A.T+.01*np.eye(9)
        val = (np.linalg.slogdet(K)[1]+6*np.log(.01) if kind == 'D'
               else -np.trace(np.linalg.inv(K))-6/.01)
        gain = np.empty((len(X), len(ids)))
        for j,i in enumerate(ids):
            reduced = np.delete(A,j,axis=0)
            B = (np.eye(15) - reduced.T@np.linalg.solve(
                reduced@reduced.T+.01*np.eye(8),reduced))/.01
            XB = X@B
            h = 1 + np.sum(XB*X,axis=1)
            benefit = np.log(h) if kind == 'D' else np.sum(XB*XB,axis=1)/h
            gain[:,j] = benefit-benefit[i]
    gain[ids, :] = -np.inf
    return float(val), gain


def select(kind):
    """Return design and diagnostics, including CPU seconds for all starts."""
    t = process_time()
    if kind not in ('D', 'I', 'D9'):
        raise ValueError(kind)
    grid = np.array(list(product([-1., -.5, 0., .5, 1.], repeat=4)))
    X = features(grid, full=kind!='D9')
    rng = np.random.default_rng(71259)
    starts = [_start(X)]
    while len(starts) < 4:
        ids = rng.choice(len(X), 9, replace=False)
        if np.linalg.matrix_rank(X[ids]) == 9:
            starts.append(ids)
    logs = []
    for ids in starts:
        old = -np.inf
        for it in range(100):
            value, gains = _score(X, ids, kind)
            assert value > old
            best = float(gains.max())
            if best <= 1e-9:
                break
            # Numerical ties resolved by grid order then input row.
            i, j = np.unravel_index(np.argmax(gains >= best-1e-10), gains.shape)
            ids[j] = i
            old = value
        else:
            raise RuntimeError('exchange iteration limit reached')
        logs.append(dict(value=value, exchanges=it, max_gain=best))
    k = int(np.argmax(np.round([r['value'] for r in logs], 9)))
    z = grid[np.sort(starts[k])].copy()
    assert len(np.unique(z, axis=0)) == 9 and np.linalg.matrix_rank(features(z, kind!='D9')) == 9
    return z, dict(kind=kind, choice=k, starts=logs, cpu=process_time()-t)


def get(kind):
    """Return the nine selected rows in [-1,1]^4 in grid order."""
    return select(kind)[0]


if __name__ == '__main__':
    for kind in ('D','I','D9'):
        x, info = select(kind)
        print(info)
        print(x)
