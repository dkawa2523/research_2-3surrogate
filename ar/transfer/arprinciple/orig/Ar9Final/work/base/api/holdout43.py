"""Independent follow-up registered after primary endpoints. New geometries, one new gas and an out-of-family escape rate."""
from rescale import *
import sys
from itertools import product
designs=[
(False,make((23,43,63,83),22,29,36,67,16,(4,149))),
(False,make((35,53,71),32,27,38,74,13,(8,168))),
(False,make((43,62,81,100),42,35,50,83,17,(9,153))),
(True, make((70,86,102,118),23,32,39,91,15,(13,151))),
(True, make((59,80,103),39,34,43,84,15,(6,145))),
(False,make((26,44,62,80),31,29,39,70,14,(64,144))),
(False,make((45,69,92),37,31,41,76,15,(16,95))),
(False,make((31,45,59,73),25,26,37,69,11,(14,163)))]
def law(i,g):
    m=op(g).mesh
    A=55.
    if i:
        x=(m.r[None,:,None]/R)**2+(2*m.z[:,None,None]/H-1)**2
        A=55.+28.*(x-(x*m.v).sum()/m.vol)
    return [.46,1.96,A,.235,.79]
def get(i):
    r=[];c=[]
    for d,I in shots[:3]:
        tic=process_time()
        r.append(compute(law(i,'ax'),d,I)[0]);c.append(process_time()-tic)
    print('inference',i, infer(r[2:]),infer(r[:2]),flush=True)
    np.savez(f'hold/ax{i}.npz',records=r,cpu=c)
def pred(t):
    i,name=t
    v=np.load(f'hold/ax{i}.npz')
    a=perform(v['records'],designs,name)
    acq=v['cpu'][:2].sum() if name=='two' else v['cpu'][2]
    a['cost']=[acq,*a['cost']]
    print(i,name,sum(a['cost']),max(a['rms']),sum(np.array(a['rms'])>.1),flush=True)
    np.savez(f'hold/{name}{i}.npz',**a)
def ref(t):
    g,i,j,k,I=t
    tic=process_time()
    y,b=compute(law(i,g),designs[j][1][k],I,g)
    return reduce(op(g).mesh,y[2]),[*t,process_time()-tic,*b],y[[0,2]].astype('f4')
def middle(job):
    i,j,I=job
    a,b=[ref(('X',i,j,k,I)) for k in range(2)]
    return 200*(b[0][:-1]-a[0][:-1])/(a[0][-1]+b[0][-1]),[a[1],b[1]]
def check():
    from reference43 import save
    B=[]
    with get_context('fork').Pool(6) as pool:
        for g in 'FX':
            out=pool.map(ref,list(product([g],range(2),range(len(designs)),range(2),currents)),chunksize=1)
            V=np.array([x[0] for x in out]).reshape(2,len(designs),2,3,9)
            np.savez(f'hold/ref{g}.npz',D=contrast(V),V=V)
            if g=='X':np.save('hold/x.npy',np.array([x[2] for x in out]))
            save([x[1] for x in out],f'hold/{g}.csv')
            B.append(contrast(V))
            print(g,flush=True)
        f,d=B
        keep=(label(f)==label(d))&(label(f)!=0)
        z={idx:[6.,17.,d[idx][0],d[idx][2]] for idx in zip(*np.where(keep))}
        rows=[]
        for _ in range(7):
            jobs={}
            for (i,j,s),(l,r,a,b) in z.items():jobs.setdefault((i,j,(l+r)/2),[]).append(s)
            for t,(v,meta) in zip(jobs,pool.imap(middle,jobs)):
                i,j,I=t;rows.extend(meta)
                for s in jobs[t]:
                    l,r,a,b=z[i,j,s]
                    z[i,j,s]=[l,I,a,v[s]] if a*v[s]<=0 else [I,r,v[s],b]
            save(rows,'hold/root.csv')
            pd.DataFrame([(*k,*v) for k,v in z.items()],columns='i j s lo hi fl fh'.split()).to_csv('hold/brackets.csv',index=False)
            print('roots',len(rows),flush=True)
if __name__=='__main__':
    if 'pred' in sys.argv:
        for i in range(2):get(i)
        with get_context('spawn').Pool(3) as pool:pool.map(pred,list(product(range(2),['single','two','scale'])))
    if 'ref' in sys.argv:check()
