"""Post hoc budget challenge, time acquisition, both solves and readouts; also retain low-only predictions."""
from predict50 import *
import tempfile,inspect
from contextlib import redirect_stdout
import io
src=inspect.getsource(trial).replace("['post14'],'post6'","['low','post14'],'post6'")
exec(src,globals())
dest=Path('cheap');dest.mkdir(exist_ok=True)
def central():
    start=process_time()
    # A descriptor of phase and amplitude of spatially varying current. No 3D responses.
    y=np.stack([axis(k) for k in ks[1:]])
    gram=np.clip(abs(y@y.conj().T),0,1)
    d=np.sqrt(1-gram**2);np.fill_diagonal(d,0.)
    med=ks[1:][int(d.sum(1).argmin())]
    return med,process_time()-start
def bench(arg):
    k,med,order=arg
    t=process_time()
    setup(k)
    G['C47']=design.grids['C47']=(18,15,24,7,order)
    kind='post' if order==6 and k==med else 'base'
    path=dest/str(order);path.mkdir(exist_ok=True)
    with redirect_stdout(io.StringIO()):
        trial(k,10,kind,str(path),[devices[j] for j in js])
    sec=process_time()-t
    out=np.load(path/f'b{k}_{kind}10.npz')
    if order==10:
        v=np.load(f'pre/b{k}_base10.npz')
        for a in ['low','D','L']:np.testing.assert_allclose(out[a],v[a],rtol=1e-9)
    return [k,med,order,sec+out['ca'].item()]
if __name__=='__main__':
    med,t=central()
    print('central',med,t,flush=True)
    jobs=list(product(ks[1:],[med],[6,10]));np.random.default_rng(5050).shuffle(jobs)
    with Pool(2,maxtasksperchild=1) as pl:
        rows=[]
        for r in pl.imap_unordered(bench,jobs):
            print(r,flush=True);rows.append(r)
            pd.DataFrame(rows,columns='k med order cpu'.split()).assign(diag=t).sort_values(['k','order']).to_csv(dest/'cpu.csv',index=False)
