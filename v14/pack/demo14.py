"""From one raw thermal field to cell-averaged 3D temperatures. See README for assumptions."""
from fit14 import (np, basis, tempfit, unwhole, weights, analytic, evaluate, source,
                   keysother, source_fields, cfg, bl, Path)

def save_model(temperature):
    """48 planes x n radial cells. Unit radius, incident flux profile as in inputs14.load."""
    y=np.asarray(temperature,dtype=float)
    if y.ndim!=2 or y.shape[0]!=48:raise ValueError("expected 48 depth planes")
    w,q,_=basis(y.shape[1],1)
    m=(y@w[:,0])/q[0]
    if not (m[-1]>0 and np.all(np.diff(m)<0)):raise ValueError('mean temperature not passive')
    blob=tempfit(y)
    mm,a=unwhole(blob)
    if not np.all(np.diff(mm)<0):raise ValueError('insufficient storage precision')
    return blob

def geometry(nx,ny,width,height):
    """Share the result across all runs on the same rectangle and units."""
    return weights((nx,ny,width,height),None)

def predict(blob,depth,flux,table):
    """Return 48 x nx x ny. flux is a 2D area density, depth is a plane index."""
    if len(blob)!=256 or depth not in range(48):raise ValueError('check model and depth')
    op=analytic(blob,depth)
    return evaluate(op,flux,table).reshape(48,*flux.shape)

if __name__=='__main__':
    # The example uses a synthetic problem with interfaces between observed planes.
    d=Path('demo');d.mkdir(exist_ok=True)
    y=source(keysother()[0],'hidden')
    model=save_model(y);w=geometry(*cfg)
    z=predict(model,bl[1],source_fields()[1],w)
    np.savez_compressed(d/'prediction.npz',input2d=y,depth=bl[1],heat=source_fields()[1],temperature=z)
    (d/'model.bin').write_bytes(model)
    print(len(model),'bytes',z.shape,float(z.max()))
