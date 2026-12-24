"""Exploratory control: restore all degree-two interactions to the common single-row operator."""
from freeze import *
import core,trainpair,probe
root=Path('../extra')
def quad(p):return basis(inputs(p),27)[:,:21]
def reroute():
    for a in (core,trainpair):
        a.A=root/'weights';a.U=quad
    trainpair.Bdir=root/'frozen'
    trainpair.loadw=loadw2
def loadw2(phi,k):
    if k=='free':return np.array(json.loads((Path('../frozen')/f'probe{phi}.json').read_text())['3']['w'])
def spawn(args):
    phi,k=args;reroute()
    trainpair.fit(phi,k)
if __name__=='__main__':
    if sys.argv[1]=='u':
        reroute();core.train(int(sys.argv[2]),1)
    else:
        with mp.get_context('fork').Pool(int(sys.argv[1]),maxtasksperchild=1) as pool:
            pool.map(spawn,[(p,k)for k in ('density','current','free','heat','wide') for p in phases],chunksize=1)
