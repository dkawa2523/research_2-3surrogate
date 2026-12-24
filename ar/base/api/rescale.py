"""Exploratory. F/X endpoint results seen. No extra 2D simulations. Reset density and power only at each of three expansion points."""
from predict43 import *
def scale_rec(rec,ratio):
    x=rec.copy()
    x[[0,2]]*=ratio**2
    return x
def perform(data,designs,which,idx=2):
    tic=process_time()
    rec=data[idx]
    t=infer(rec[None])
    t1=process_time()
    if which=='scale':
        X=[scale_rec(rec,I/shots[idx][1]) for I in (4.6,13.,7.5)]
    elif which=='single':X=[rec]
    elif which=='two':
        t=infer(data[:2])
        X=[data[0],data[1],np.sqrt(data[0]*data[1])]
    else:raise KeyError
    ops=[Chord(x,t,12) for x in X]
    t2=process_time()
    values=[];errors=[];fields=[]
    for j,(large,row) in enumerate(designs):
        for d in row:
            for I in currents:
                b=ops[0 if len(X)==1 else anchor(4 if large else 0,I)]
                out=b.run(d,I)
                fields.append(out[::-1].astype('f4'))
                values.append(reduce(b.op.m,out[0]))
                errors.append(b.trace[-1])
    V=np.array(values).reshape(-1,2,3,9)
    d=contrast(V);r=roots(d)
    return dict(V=V,D=d,B=r,rms=errors,cost=[t1-tic,t2-t1,process_time()-t2],fields=fields)
def trial(i):
    data=np.load('obs_ax.npy')[i]
    ds=[(j in (4,5,9),row) for j,row in enumerate(coils)]
    a=perform(data,ds,'scale')
    print(i,sum(a['cost']),max(a['rms']),(np.array(a['rms'])>.1).sum(),abs(label(a['D'])).sum(),flush=True)
    np.savez(f'scale{i}.npz',**a)
if __name__=='__main__':
    with get_context('spawn').Pool(2) as pool:pool.map(trial,range(4))
