from model46 import *
from score43 import project
def trial(job):
    g,k,j,p,I=job
    lib=[A,B][k//2];b=lib.Bpair[k%2]
    start=process_time()
    try:
        x,v=lib.solve(b,new[j][p],I,g)
        field=project(x[[0,2]],op('F').mesh).astype('f4') if g=='X' else None
        return [*job,process_time()-start,max(v[1:6]),v[6],v[7],*reduce(op(g).mesh,x[2])],field
    except (ValueError,ArithmeticError,RuntimeError,AssertionError) as ex:
        print('failed',job,ex,flush=True)
        return [*job,process_time()-start,*np.full(12,np.nan)],None
cols='g k j p I cpu residual W rf'.split()+['u%d'%s for s in range(9)]
def run(g,n=5):
    with Pool(n) as pool:
        z=np.full((4,8,2,5,9),np.nan)
        if g=='X':Q=np.full((4,8,2,4,2,12,18,32),np.nan,dtype='f4')
        rows=[]
        for k in (0,1,2,3):
            order=[0,3,4,7,1,2,5,6]
            jobs=list(product([g],[k],order,range(2),curr[J]))
            for row,q in pool.imap(trial,jobs,chunksize=1):
                _,k0,j,p,I=row[:5]
                ii=curr.tolist().index(I)
                rows.append(row);z[k0,j,p,ii]=row[-9:]
                if g=='X' and q is not None:Q[k0,j,p,J.index(ii)]=q
            d=pd.DataFrame(rows,columns=cols)
            print(g,k,'n',len(d),'cpu',d.cpu.sum(),'max residual',d.residual.max(),'bad',d.residual.isna().sum(),flush=True)
            d.to_csv(f'ref/{g}.csv',index=False);np.save(f'ref/{g}.npy',z)
        if g=='X':np.save('ref/project.npy',Q)
if __name__=='__main__':
    for g in sys.argv[1]:run(g,int(sys.argv[2]))
