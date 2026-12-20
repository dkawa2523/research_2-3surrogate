from study import *
from multiprocessing import Pool
import sys
from pathlib import Path

# Exact volume squared norm for a low-rank approximation without repeated 3D arrays.
# Directly evaluate the modal residual on the full grid for every design.
def scores(op,bench):
    U,W=op
    ans=[]
    for (l,f,S),truth in zip(targets(),bench):
        pred=U@(W@S)
        diff=(pred-truth)*f
        d0=norm(diff[:,0]);d1=norm(diff[:,1:])
        t0=norm(truth[:,0]*f[0]);t1=norm(truth[:,1:]*f[1:])
        ans.append((np.hypot(d0,d1)/np.hypot(t0,t1),d1/t1,d0/t0))
    return ans
def run(batch):
    kind,seed,noise,ix,methods=batch
    mat=material_case(seed,kind)
    mtrue,atrue=mat;utrue=direct(*mat,lam[1:2])[:,0]
    T=obs(mat,seed,noise)
    frozen={k:state(T,k) for k in methods if k not in WARM and k!='oracle'}
    rows=[]
    for b in ix:
        bench=[direct(*mat,l,b) for l,_,_ in targets()]
        for k in methods:
            st=mat if k=='oracle' else (state(T,k,b) if k in WARM else frozen[k])
            Y=transfer(st,b)
            op=compile_op(Y)
            scores7=np.array(scores(op,bench))
            if type(st)==tuple:
                mm=st[0]
                used=direct(*st[:2],lam[1:2])[:,0]
                before=(st[2] if len(st)==3 and st[2] is not None else used)
                d=mm-mtrue
                base=(b+1)*d[b]**2;tail=d[b+1:]@d[b+1:]
                mrel=np.sqrt((base+tail)/((b+1)*mtrue[b]**2+norm(mtrue[b+1:])**2))
                assert np.max(abs(scores7[:,2]-mrel))<1.e-8,(k,b,mrel,scores7[:,2])
                more=[base,tail,abs(before[b]-utrue[b]),abs(used[b]-utrue[b]),np.sum(st[1]==0)]
            else:
                more=[np.nan]*5
            rows.append((kind,seed,noise,b,k,*scores7[:,0],*scores7[:,1],scores7[0,2],*more))
    return rows
columns=['mat','seed','noise','b','method']+['e'+str(i) for i in range(7)]+['c'+str(i) for i in range(7)]+['dc','base','tail','u0','u1','zeros']
methods=LABELS+['raw11','rawkr','raw10','oracle']
def plan(kind):
    if kind=='main':
        return [(typ,seed,.001,range(48),methods) for typ,start in [('six',101),('irreg',601)] for seed in range(start,start+24)]
    if kind=='precision':
        keys=EXTRA+['v11half','v11inc','v11map','raw11','fit16','v10','C16','R16','Rb','C16b','krr']
        return [(typ,seed,noise,(0,)+depths,keys) for typ in ['unseen','irreg'] for seed in range(815,839) for noise in [0.,.0001,.001]]
    if kind=='aux':
        keys=['R16','Rb','z32','zmu','C16','C16b','Z16','v10','fit16','v11half','v11map','v11inc','krr','raw11','oracle']
        return [(typ,seed,noise,(0,)+depths,keys) for typ,noise in [('smooth',.001),('irreg',0.),('irreg',.0001),('irreg',.003)] for seed in range(701,717)]
    return [('irreg',602,.001,[0,17,41],methods)]
def main(part):
    todo=plan(part);targets()
    allrows=[]
    with Pool(4) as pool:
        for i,rs in enumerate(pool.imap(run,todo)):
            allrows.extend(rs)
            if i%4==0:print(i+1,len(todo),flush=True)
    df=pd.DataFrame(allrows,columns=columns)
    df.to_csv('data/'+part+'.csv.gz',index=False,float_format='%.11g',compression='gzip')
    print(df.groupby('method').e0.median()*100)
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'small')
