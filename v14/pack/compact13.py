"""Secondary evaluation with revised encoding cost. Single-threaded kernels shared."""
from physics import *
from time import perf_counter_ns as ns
from pathlib import Path
import hashlib
import pandas as pd
from cases import material,archive,levels
from blind import depthlist
from multiprocessing import Pool
from fixed import decoder
from heat import direct
from targets13 import targets
imax=np.maximum.outer(np.arange(N),np.arange(N))
def coeff(c):
    tr,cz,cq=c
    beta=q[1]/q[0]
    vr=(cq[1,1]-2*beta*cq[0,1]+beta**2*cq[0,0])/mu**2
    return np.sqrt(vr*cz.sum()/N/tr),cz.diagonal()*vr/tr
col,un=coeff(smooth),coeff(white)
eye=np.eye(16)
def simple(Y,b=None,k=1,adapt=True):
    t=(Y@W[:,:k+1]).T.copy()
    m=t[0]/q[0];g=m[imax]
    nd=k*N
    X=np.empty((nd+16 if adapt else nd,16))
    h=np.empty(len(X))
    X[:nd].reshape(k,N,16)[:]=g@(t[1:,:,None]*B)
    h[:nd].reshape(k,N)[:]=(q[1:k+1,None]*m-t[1:])/l[:k,None]
    if adapt:
        e=Y@P
        power=e.ravel()@e.ravel()
        c,z=col if (e[1:].ravel()@e[:-1].ravel())>.5*power else un
        if power<1.e-17:power=0.
        u=t[1]/q[1]
        a0=max(1.e-8,(m[0]-u[0])/(mu*(m@u)))
        eta=c*np.sqrt(power)
        X[nd:]=(eta/a0)*eye
        h[nd:]=eta
        if b is not None:
            R=m[:-1]-m[1:]
            if (b+1)*power*z[b]>=(a0*t[1,b]*np.partition(R,23)[23])**2:b=None
    if b is not None:
        f=np.sqrt(b+1.)
        X[b:nd:N]*=f;h[b:nd:N]*=f
    return pack(m,nnls(X,h)[0])
names=['base7','reg1','known1','reg7','old1','baseB7']
args=[(False,7,False),(False,1,True),(True,1,True),(False,7,True),(False,1,False),(True,7,False)]
def pre():
    inputs=[];rows=[];files=[]
    for fam,start in [('irreg',8201),('unseen',8301)]:
        for seed in range(start,start+20):
            mat=material(seed,fam)
            for mode in ['smooth','white']:
                for e in levels:
                    if mode=='white' and e==0:continue
                    Y=archive(seed,e,mode,profile='outer',mat=mat)[0]
                    inputs.append(Y)
                    fixed=[None if known else simple(Y,None,k,a) for known,k,a in args]
                    for b in depthlist:
                        files.extend([simple(Y,b,k,a) if known else z for (known,k,a),z in zip(args,fixed)])
                        rows.append([len(inputs)-1,fam,seed,mode,e,b])
    pd.DataFrame(rows,columns='row family seed mode noise b'.split()).to_csv('data/compkey.csv',index=False)
    Path('data/compact.bin').write_bytes(b''.join(files))
    with open('data/compact.sha','w') as f:
        for name in ['data/compact.bin','data/compkey.csv','compact13.py']:
            print(hashlib.sha256(Path(name).read_bytes()).hexdigest(),name,file=f)
    print('sealed',len(inputs),len(rows),flush=True)
    times=[];rng=np.random.default_rng(427)
    for rep in range(4):
        for j,Y in enumerate(inputs):
            b=int(rng.choice(depthlist))
            for l0 in rng.permutation(len(args)):
                known,k,reg=args[l0]
                t=ns();simple(Y,b if known else None,k,reg);elapsed=ns()-t
                times.append([rep,j,names[l0],elapsed/1.e3])
    d=pd.DataFrame(times,columns='rep row method us'.split())
    d.to_csv('data/compact_timing.csv',index=False)
    print(d.groupby('method').us.quantile([.5,.9]).unstack(),flush=True)
def job(task):
    family,seed,b,indices,blob=task
    mat=material(seed,family)
    refs=[direct(*mat,l,b) for l,f,S in targets()]
    out=[]
    for i,binrow in zip(indices,blob):
        for j,k in enumerate(names):
            U,w=decoder(binrow[256*j:256*(j+1)],b)
            e=[norm((U@(w@S)-truth)*f)/norm(truth*f) for truth,(_,f,S) in zip(refs,targets())]
            out.append([i,k,*e])
    return out
def evaluate():
    for line in Path('data/compact.sha').read_text().splitlines():
        h,f=line.split();assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    d=pd.read_csv('data/compkey.csv')
    buf=Path('data/compact.bin').read_bytes()
    L=256*len(names);assert len(buf)==L*len(d)
    jobs=[(*key,g.index.tolist(),[buf[i*L:(i+1)*L] for i in g.index]) for key,g in d.groupby(['family','seed','b'])]
    targets();values=[]
    with Pool(4) as pool:
        for rows in pool.imap(job,jobs,chunksize=2):values.extend(rows)
    cols=['e'+str(i) for i in range(7)]
    r=pd.DataFrame(values,columns=['idx','method']+cols).join(d,on='idx')
    r.to_csv('data/compact_test.csv.gz',index=False,compression='gzip',float_format='%.12g')
    u=r.groupby(['mode','noise','method'])[cols].apply(lambda g:np.median(g.values)*100).unstack()
    for k in ['reg1','known1','reg7']:u['gain_'+k]=100*(1-u[k]/u.base7)
    print(u.round(5).to_string())
    u.to_csv('data/compact.csv')
if __name__=='__main__':
    import sys
    if sys.argv[1]=='pre':pre()
    if sys.argv[1]=='score':evaluate()
