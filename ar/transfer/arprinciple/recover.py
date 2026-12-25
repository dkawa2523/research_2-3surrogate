"""Recover conditional 2D initial states from T and mean n only.

Run python recover.py --prepare once to isolate the allowed fields.
Then python recover.py, python recover.py --flat, python recover.py --template.
Neither the recovery nor its stopping rule consults any reference fields.
"""
import argparse
import time
import numpy as np
from scipy.sparse import bmat,csr_matrix
from scipy.sparse.linalg import spsolve
from common import ROOT,engine
from domain import coords,wall


def prepare():
    # These split files are the complete list of 2D labels used by run().
    with np.load(ROOT/'labels/mean.npz') as f:
        nbar,tbar = f['avg'][:,:2,0,0].T
    with np.load(ROOT/'labels/T.npz') as f:
        T = np.exp(.5*f['T'])
    np.savez(ROOT/'recover_input.npz',nbar=nbar,T=T)
    np.savez(ROOT/'recover_input_flat.npz',nbar=nbar,tbar=tbar)
    np.savez(ROOT/'recover_input_template.npz',nbar=nbar,tbar=tbar,center=T[1])


def iterate(lab,em,F,T,nbar,limit=22):
    """Use after lab.update sets the known wall. T has shape (12,18,1)."""
    m,p = em.mesh,lab.ph
    groups = F.__globals__['groups']
    V = m.v
    w = V.ravel()/V.sum()
    q = csr_matrix(w[:,None])
    c = p.scale*6.2e-16
    H = np.zeros_like(T)
    R = np.zeros_like(T)
    D,_,W = p.transport(m,T,p.gas)
    for step in range(1,limit+1):
        u = H+R
        k = p.gas.rates(T)[0]+p.scale*2.05e-13*np.exp(-4.95/T)*u
        A = p.graph(m,p.face(m,D)*m.g,W-V*k)
        KKT = bmat([[A,q],[q.T,None]],format='csr')
        y = spsolve(KKT,np.r_[(V*c*u*u).ravel(),nbar])
        N = y[:-1].reshape(m.shape)
        if not np.all(N>0):
            raise ArithmeticError(('nonpositive n',step,N.min()))
        H,R = groups(m,lab.media,N,T,H,R,1.e-12)
        if not (np.all(H>0) and np.all(R>0)):
            raise ArithmeticError(('nonpositive h or r',step,H.min(),R.min()))
        yield step,N,H,R,y[-1]


def run(mode=''):
    """Return a dict of log[n,T^2,h,r] and cumulative CPU seconds for all 9."""
    assert mode in ('','flat','template')
    suffix = '_'+mode if mode else ''
    # Shared baseline import overhead is reported separately.
    t0 = time.process_time()
    lab = engine()
    start = time.process_time()
    em,F = lab.rs.setup('M',0.,True)
    m = em.mesh
    with np.load(ROOT/f'recover_input{suffix}.npz') as f:
        nbar = f['nbar']
        if mode=='flat':
            temperatures = np.broadcast_to(f['tbar'][:,None,None],(9,12,18))
        elif mode=='template':
            temperatures = f['center'][None,:,:]*(f['tbar']/f['tbar'][1])[:,None,None]
        else:
            temperatures = f['T']
    cases = coords()
    checkpoints = (1,3,5,22)
    outputs = {'import_seconds':start-t0}
    for k in checkpoints:
        outputs[f'x{k}'] = np.empty((9,4,12,18))
        outputs[f'lagrange{k}'] = np.empty(9)
    setup = time.process_time()-start
    outputs['setup_seconds'] = setup
    for k in checkpoints:
        outputs[f'seconds{k}'] = setup
    for i,(a,T) in enumerate(zip(cases,temperatures)):
        begin = time.process_time()
        lab.update(3.,wall(a,m),F)
        for step,n,h,r,lam in iterate(lab,em,F,T[...,None],nbar[i]):
            if step in checkpoints:
                U = np.stack([n[...,0],T*T,h[...,0],r[...,0]])
                outputs[f'x{step}'][i] = np.log(U)
                outputs[f'lagrange{step}'][i] = lam
                outputs[f'seconds{step}'] += time.process_time()-begin
    np.savez(ROOT/f'recover{suffix}.npz', **outputs)
    print(mode or 'all T', {k:v for k,v in outputs.items() if 'seconds' in k})
    # Match the legacy part-* initialization without its unrelated prior runs.
    from learn import avg, S
    tag = {'': 'recover', 'flat': 'flat', 'template': 'template2d'}[mode]
    state = outputs['x5']
    np.savez(ROOT/'labels'/f'part-{tag}.npz', initial=state, avg=avg(np.exp(state/S)))
    return outputs


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    grp = parser.add_mutually_exclusive_group()
    for name in ['prepare','flat','template']:
        grp.add_argument('--'+name,action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        run('flat' if args.flat else 'template' if args.template else '')
