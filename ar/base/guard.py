"""Control: enforce the same update cap on physical log-state components."""
import operator_test as op
from operator_test import *
op.store=Path('../guard')
steps=[]
def bounded(W,F,Q,hist):
    y=W+F;tmp=y.copy()
    if hist:
        L=np.stack([(f-F).ravel()for _,f in hist])
        beta=np.linalg.lstsq(L@L.T,-L@F.ravel(),rcond=1e-11)[0]
        for c,(yp,_)in zip(beta,hist):tmp+=c*(yp-y)
    hist.append((y,F))
    inc=.79*(tmp-W);change=Q@inc
    v=abs(full(change)).max()
    steps.append([abs(change).max(),v])
    return W+inc/max(1.,v/1.2)
op.accelerate=bounded
def fitcase(job):
    mode,p=job
    steps.clear()
    op.singlefit(job)
    if steps:np.savetxt(op.store/f'cap_{mode}{p}.csv',steps,delimiter=',')
    op.pairfit((mode,p,['self','current','state'] if mode=='cold' else ['state','current','self']))
if __name__=='__main__':
    op.store.mkdir(exist_ok=True)
    jobs=list(product(('cold','warm'),phases))
    with mp.get_context('fork').Pool(int(sys.argv[1]),maxtasksperchild=1)as pool:
        pool.map(fitcase,jobs,chunksize=1)
