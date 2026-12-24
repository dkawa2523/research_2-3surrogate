from targets import *
# New device families. No use of labels. Four compact, two medium, two broad.
settings=[
((28,43,58),17,29,41,80,15,(16,149)),
((29,45,61),22,30,43,79,14,(21,158)),
((31,46,61),15,28,40,83,13,(8,161)),
((33,49,65),26,29,37,84,14,(20,148)),
((32,47,62,77),29,26,35,75,13,(10,157)),
((47,66,85),36,30,41,81,16,(8,146)),
((60,80,100),40,33,45,86,16,(16,132)),
((73,92,111),26,30,39,82,14,(17,167))]
families=[make(*s) for s in settings]
cases=[(i,b) for b in [.4,.6,.5] for i in [0,1]]
def acquire(a):
    import transport44 as ref
    i,b=cases[a]
    X=[];cost=[];logs=[]
    for j in (2,1,4,0):
        t=process_time()
        try:y,z=ref.solve(i,*shots[j],beta=b)
        except ArithmeticError as ex:
            print(a,j,ex,flush=True);y=np.full((4,12,18,1),np.nan);z=np.full(11,np.nan)
        cost.append(process_time()-t);X.append(y);logs.append(z)
    print(a,cost,flush=True)
    np.savez(f'lab/rec{a}.npz',X=X,cpu=cost,log=logs)
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as pool:pool.map(acquire,range(len(cases)))
