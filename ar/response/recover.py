from truth import *
from dispute import cases
def run(job):
    g,j,a=job
    if (ROOT/f'ref/{g}{j}.npz').exists():return ('already',g,j)
    return one(job)
if __name__=='__main__':
    for f in ['prior.sha256','extra.sha256']:subprocess.run(['sha256sum','--quiet','-c',f],check=True)
    alljobs=list(jobs())+[(g,50+2*ix+j,a) for g in ('M','V') for ix,j,a in cases()]
    items=[x for x in alljobs if not (ROOT/f'ref/{x[0]}{x[1]}.npz').exists()]
    print('missing',len(items),flush=True)
    with get_context('fork').Pool(2,maxtasksperchild=4) as p:
        for r in p.imap_unordered(run,items):print(r,flush=True)
