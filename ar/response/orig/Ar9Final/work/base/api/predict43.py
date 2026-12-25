from targets import *
from closure import *
from correct import Correct
from transfer import Modal
from meridional import Probe
from multiprocessing import get_context
class Chord(Correct):
    def __init__(self,x,t,steps,grid='F'):
        self.steps=steps
        ma=op('ax').mesh
        self.op=Modal(0,grid=grid,record=x[:3],skip=True,known=gas)
        m=self.op.m
        mm=2*np.sin(pi*np.arange(m.nt//2+1)/m.nt)*m.nt/(2*pi)
        b=self.b=Local(ma,x,t).maps(mm)
        yn=b.factors[0].solve(np.r_[np.zeros(b.N),(x[2]*ma.v).ravel()/(e*scale),np.zeros(b.N)])[:b.N].reshape(ma.shape)
        self.eta=(yn*ma.v).sum()/(x[0]*ma.v).sum()
        self.x0=np.broadcast_to(b.x.reshape(3,m.nz,m.nr,1),(3,*m.shape))
        self.t=Local(m,np.broadcast_to(x,(4,*m.shape)),t);self.diagnostics=[]
    def quench(self,m,P):return 0.
def anchor(j,I):
    if j in [4,5,9]:return 2 if I==6. else 1
    return 2 if I==10 else int(I==17.)
def run(job):
    i,method,steps=job; tic=process_time()
    data=np.load('obs_ax.npy')[i]
    count=[2] if method=='single' else [0,1,2]
    if method=='inner':count=[0,1,4]
    if method=='outer':count=[0,1,5]
    if method=='two':count=[0,1]
    if method=='onefit':count=[0,1,2]
    X=data[count];cpu=pd.read_csv('ax_audit.csv');cpu=cpu[(cpu.grid=='ax')&(cpu.i==i)&(cpu.j.isin(count))].cpu.sum()
    a=infer(X[2:] if method=="onefit" else X,method)
    if method=='nominal':a=centre
    t1=process_time()
    anchors=[X[0]] if len(X)==1 else [X[0],X[1],np.sqrt(X[0]*X[1])]
    solvers=[Chord(x,a,steps) if steps else Probe(x,a) for x in anchors]
    t2=process_time()
    flat=[]; vals=[]; diags=[]
    for j,row in enumerate(coils):
        for d in row:
            for I in currents:
                predictor=solvers[0 if len(X)==1 else anchor(j,I)]
                if steps:
                    y=predictor.run(d,I)
                    flat.append(y[::-1].astype('f4'))
                    diags.append(predictor.trace[-1])
                    vals.append(reduce(predictor.op.m,y[0]))
                else:
                    vals.append(predictor.predict(d,I))
                    diags.append(predictor.last[2])
    V=np.array(vals)
    if steps:V=V[:,None,:]
    V=V.transpose(1,0,2).reshape(V.shape[1],len(coils),2,3,9)
    D=contrast(V)
    B=roots(D)
    cost=[cpu,t1-tic,t2-t1,process_time()-t2]
    np.savez('pred/%d_%s_%d.npz'%job,V=V,D=D,B=B,cost=cost,t=a,rms=diags,fields=flat)
    print(job,np.round(cost,3),round(sum(cost),3),np.round(a,5),np.max(diags),np.sum(np.array(diags)>.1),np.sum(abs(label(D)),axis=(1,2)),flush=True)
if __name__=='__main__':
    import sys
    Path('pred').mkdir(exist_ok=True)
    def series():
        for k in sys.argv[1:]:
            method,steps=k.split('-')
            for i in range(4):yield i,method,int(steps)
    with get_context('spawn').Pool(6,maxtasksperchild=1) as pool:
        list(pool.imap_unordered(run,list(series())))
