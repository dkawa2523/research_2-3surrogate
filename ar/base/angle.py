"""Secondary check with phi45 withheld. Neither 45 weights nor labels read."""
import numpy as np, hashlib
from pathlib import Path
F=Path('../frozen')
methods=('geom','current','heat','density','shield','free','wide','direct','direct17')
def predict(j0,j90):
    return (j0.real+j90.real)/2+1j*(j90.real-j0.real)/2
if __name__=='__main__':
    preds={}
    for k in methods:
        preds[k]=predict(*[np.load(F/f'{k}{p}.npz')['pred'] for p in (0,90)])
    np.savez(F/'interpolate.npz',**preds)
    (F/'angle.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n'for p in [Path('angle.py'),F/'interpolate.npz']))
