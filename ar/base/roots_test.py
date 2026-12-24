from path_test import *
from scipy.optimize import brentq
folder=Path('../cross');folder.mkdir(exist_ok=True)
def measure(arg):
    phase,eps=arg
    path=folder/f'r{phase}_{eps}.csv'
    if path.exists():return path.name
    cfg=(phase,eps,1.,0.);row=cases[0];em,fn,b=setup_case(row)
    rows=[]
    # Independent equation roots; full and truncated operators use identical brackets.
    for k in (16,3,4):
        tic=clock();pts=[]
        def obj(i):
            r=(i,*row[1:])
            out=solveproject(r,em,fn,b,cfg,[k],1.5e-12)[0]
            pts.append((i,*out))
            return out[1]/(eps**2)
        root,flag=brentq(obj,8.0,14.,xtol=2.e-7,full_output=True)
        assert flag.converged
        x=min(pts,key=lambda x:abs(x[0]-root))
        rows.append([phase,eps,k,root,x[2],max(z[5] for z in pts),len(pts),clock()-tic])
        print('root',rows[-1],flush=True)
    pd.DataFrame(rows,columns='phase eps K I J res calls cpu'.split()).to_csv(path,index=False)
    return path.name
if __name__=='__main__':
    jobs=list(product([0,45],[.02,.04,.08]))
    with mp.get_context('fork').Pool(int(sys.argv[1]),maxtasksperchild=1)as pool:
        for a in pool.imap_unordered(measure,jobs,chunksize=1):print(a,flush=True)
