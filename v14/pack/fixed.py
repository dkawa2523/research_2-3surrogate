"""Exact same decoder and 256 bytes. Vary only the encoder. None means blind."""
from study import *
from experiment import scores
from multiprocessing import Pool
from time import perf_counter_ns as ns
from pathlib import Path
def fit(T,count=7,priority=None):
    m=T[:,0];u=T[:,1:count+1]
    D=M(m);B=group_map(16)
    target=((m[:,None]-u)*q[1:count+1]/lam[1:count+1]).T
    design=np.stack([D@(v[:,None]*B) for v in (u*q[1:count+1]).T])
    w=np.ones(48)
    if priority=='avg':
        w=np.sqrt((2*np.arange(48)+1.)/48)
    elif priority is not None:
        w[int(priority)]=np.sqrt(int(priority)+1.)
    coeff=nnls((design*w[None,:,None]).reshape(-1,16),(target*w[None,:]).ravel())[0]
    data=f32(np.r_[m,coeff])
    assert len(data)==256
    return data
def decoder(data,b):
    # Always exactly the same 64 float32 reads, 48x16 expansion, 64 responses, basis and online code.
    a=read(data)
    return compile_op(direct(a[:48],group_map(16)@a[48:],q64,b))
names=['one','two','seven','oneB','twoB','sevenB','sevenAvg']
def run(args):
    kind,seed,noise,idx=args
    mat=material_case(seed,kind)
    T=obs(mat,seed,noise)
    a={k:fit(T,n) for k,n in zip(names[:3],[1,2,7])}
    a['sevenAvg']=fit(T,7,'avg')
    assert a['seven']==encode(T,'fit16')
    result=[]
    for b in idx:
        bench=[direct(*mat,l,b) for l,f,S in targets()]
        for k,n in zip(names[3:6],[1,2,7]):a[k]=fit(T,n,b)
        for k in names:
            op=decoder(a[k],b)
            values=np.asarray(scores(op,bench))
            result.append([kind,seed,noise,b,k,*values[:,0],*values[:,1]])
    return result
def main():
    tasks=[(typ,seed,noise,(0,)+depths) for typ,start in [('irreg',1001),('unseen',1101)] for seed in range(start,start+24) for noise in [0.,.001]]
    targets();rows=[]
    with Pool(4) as pool:
        for i,R in enumerate(pool.imap(run,tasks)):
            print(i+1,flush=True) if i%10==0 else None
            rows.extend(R)
    df=pd.DataFrame(rows,columns=['mat','seed','noise','b','method']+['e'+str(i) for i in range(7)]+['c'+str(i) for i in range(7)])
    df.to_csv('data/fixed.csv.gz',index=False,float_format='%.11g',compression='gzip')
    print(df[df.b>0].melt(id_vars=['method','noise'],value_vars=['e'+str(i) for i in range(7)]).groupby(['method','noise']).value.median().unstack()*100)
if __name__=='__main__':main()
