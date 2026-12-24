"""Post-hoc allocation challenge under the same 730-update ceiling."""
import guard
from evaluate import *
folder=Path('../allocation')
def run(p):
    # Repeat the cold training to additionally save iteration 17, same real-space cap.
    guard.op.store=folder
    if not (folder/f'cold{p}.npz').exists():guard.op.singlefit(('cold',p))
    a=np.load(folder/f'cold{p}.npz');b=np.load(f'../guard/cold{p}.npz')
    assert abs(a['w14']-b['w14']).max()<1.e-9
    start();fn=phys()
    for mode,steps in [('cold',[17,10]),('warm',[4,7,10])]:
        source=(folder if mode=='cold' else Path('../guard'))/f'{mode}{p}.npz'
        u=a if mode=='cold' else np.load(source)
        for step in steps:
            path=folder/f'probe_{mode}{p}_{step}.npz'
            if path.exists():continue
            tic=clock();w=step_weight(u,source,step)
            x=full(umat(single[j0])@w);f0=fn(single[j0],x,p)
            Q,R=np.linalg.qr(vmat(twin,w,'self'))
            hist=deque(maxlen=7);V=np.zeros((4,w.shape[1]));save={}
            itmax=4 if step==17 else 16
            for it in range(1,itmax+1):
                f=fn(twin,x+full(Q@V),p)-f0;g=Q.T@cut(f)
                V=guard.bounded(V,g,Q,hist)
                if it in [4,8,16]:
                    save[f'v{it}']=np.linalg.solve(R,V)
                    save[f'cost{it}']=clock()-tic+u['logs'][step-1,2]
            np.savez(path,**save);print(mode,p,step,'pair',clock()-tic,flush=True)
def score():
    rows=[]
    for mode,steps in [('cold',[10,14,17]),('warm',[4,7,10,14])]:
        for step in steps:
            for it in ([4] if step==17 else ([16] if step==14 else [4,8,16])):
                for ds,q in [('A',fresh),('B',prevq)]:
                    error=[];shift=[];dj=[];j0=[];cost=[];m1=m2=0
                    for p in phases:
                        if step==14:
                            w,v,_,cpu,_=anskey(mode,p,'guard','self',step)
                        else:
                            source=(folder if mode=='cold' else Path('../guard'))/f'{mode}{p}.npz'
                            u=np.load(source)
                            f=np.load(folder/f'probe_{mode}{p}_{step}.npz')
                            w=step_weight(u,source,step);v=f[f'v{it}'];cpu=float(f[f'cost{it}'])
                        ref,n0,r0=read(ds,q,p);tic=clock()
                        z,n,r=outcomes(q,p,'self',(w,v,None));cost.append(cpu+clock()-tic)
                        e=1000*(r-r0)
                        m1+=np.maximum(0,n0-n).sum();m2+=np.maximum(0,n-n0).sum()
                        error.extend(e);shift.extend(e[1::2]-e[::2])
                        dj.extend((z.real[1::2]-z.real[::2])-(ref[1::2]-ref[::2]));j0.extend(z.real-ref)
                    total=sum(cost)+(float(np.load(d/'old.npz')['cpu']) if mode=='warm' else 0)
                    rows.append([ds,mode,step,it,step*40+10+it*10,int(m1),int(m2),np.isfinite(error).sum(),np.isfinite(shift).sum(),ma(error),ma(shift),ma(j0)*1e6,ma(dj)*1e6,total])
    f=pd.DataFrame(rows,columns='ds mode step pair updates miss false n pairs I shift J dJ seconds'.split());f.to_csv('../scores/allocation.csv',index=False)
    print(f.round(4).to_string(index=False))
if __name__=='__main__':
    if len(sys.argv)>1:
        with mp.get_context('fork').Pool(int(sys.argv[1]),maxtasksperchild=1)as pool:pool.map(run,phases,chunksize=1)
    score()
