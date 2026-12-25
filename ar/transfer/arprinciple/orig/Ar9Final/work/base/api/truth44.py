from design44 import *
from score43 import project
import transport44,sys
from itertools import product
from multiprocessing import Pool
def sample(job):
    src,a,g,j,k,I,save=job
    impl=transport44
    i,b=cases[a]
    if src=='fly':
        from transport import flight as impl
        i,b=a,.5
    tic=process_time()
    try:
        Y,z=impl.solve(i,families[j][k],I,g,beta=b)
        v=reduce(op(g).mesh,Y[2])
        f=project(Y[[0,2]],op('F').mesh) if save else None
    except (ValueError,ArithmeticError,AssertionError,RuntimeError) as err:
        print('failure',job,str(err)[:140],flush=True)
        v=np.full(9,np.nan);z=np.full(11,np.nan)
        f=np.full((2,12,18,32),np.nan) if save else None
    return v,f,[src,a,g,j,k,I,process_time()-tic,*z]
columns='source a grid j k I cpu it n T m r energy W rf Tmin Tmax nmax'.split()
def run(src,pp):
    na=2 if src=='fly' else 6
    Z=[];full=[]
    for g in ['F','X']:
        path=f'truth/{src}{g}.npz'
        if not Path(path).exists():
            it=[(src,a,g,j,k,I,g=='X') for a,j,I,k in product(range(na),range(8),currents,range(2))]
            t=[]
            for i,row in enumerate(pp.imap(sample,it,chunksize=1)):
                t.append(row)
                if (i+1)%48==0:print(src,g,i+1,flush=True)
            pd.DataFrame([z[2] for z in t],columns=columns).to_csv(f'truth/{src}{g}.csv',index=False)
            V=np.array([z[0] for z in t]).reshape(na,8,3,2,9).transpose(0,1,3,2,4)
            np.savez(path,V=V,D=contrast(V))
            if g=='X':np.save(f'truth/{src}states.npy',np.array([z[1] for z in t],dtype='f4').reshape(na,8,3,2,2,12,18,32))
        Z.append(np.load(path)['D'])
    F,X=Z
    use=(label(F)==label(X))&(label(X)!=0)&np.isfinite(F+X).all(axis=-1)
    sols={}
    for tup in zip(*np.where(use)):
        d=X[tup];ix=int(d[0]*d[1]>0);sols[tup]=[currents[ix],currents[ix+1],d[ix],d[ix+1]]
    for step in range(8):
        jobs={}
        for (a,j,s),(l,r,fl,fr) in sols.items():
            if r-l>.08:jobs.setdefault((a,j,.5*(l+r)),[]).append(s)
        if not jobs:break
        it=[(src,a,'X',j,k,I,False) for a,j,I in jobs for k in [0,1]]
        print(src,'round',step,'states',len(it),'roots',len(sols),flush=True)
        data=iter(pp.imap(sample,it,chunksize=1))
        for (a,j,I),sectors in jobs.items():
            v,_,b=next(data);w,_,c=next(data);full.extend([b,c])
            d=200*(w[:-1]-v[:-1])/(w[-1]+v[-1])
            for s in sectors:
                l,r,fl,fr=sols[a,j,s]
                sols[a,j,s]=[np.nan]*4 if not np.isfinite(d[s]) else [l,I,fl,d[s]] if d[s]*fl<=0 else [I,r,d[s],fr]
        pd.DataFrame([(*k,*v) for k,v in sols.items()],columns='a j s lo hi fl fh'.split()).to_csv(f'truth/{src}brackets.csv',index=False)
        pd.DataFrame(full,columns=columns).to_csv(f'truth/{src}rootlog.csv',index=False)
if __name__=='__main__':
    with Pool(7) as pl:
        for src in sys.argv[1:]:run(src,pl)
