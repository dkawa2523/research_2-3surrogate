from predict20 import *
A=dict(np.load('records.npz'))
cases=range(400,496)
def context(i):return 4+(i-400)//4
def grid():
    for k in ['C','M','X','D','B','V']:
        for n in (8,10,12,14):
            for m in (0,3):
                pre=int(k in ('B','V'))
                yield k,n,pre,8-pre,m,.01
    for k in ['M','X','B']:
        for n in (10,12):
            for pre,s in ([(2,10),(4,4)] if k=='B' else [(0,12),(0,5)]):
                for m in (0,3):
                    yield k,n,pre,s,m,.001
    for k in ['F','L']:
        for m in (0,3):
            a=int(k=='F')
            yield k,10,a,8-a,m,.01
primary=('B',10,1,7,0,.01)
fast=('B',10,1,7,3,.01)
ablations=['avg','te','tm','axial','plane','reverse','ideal']
def proposals():
    for t in grid():yield 'both',t
    for o in ablations:yield o,fast
def forecast(i):
    inp=inputs(i);c=context(i)
    return [(i,o,*t,stamp(predict(inp,A,c,t,o))) for o,t in proposals()]
keys='i obs k n pre post m tol'.split()
if __name__=='__main__':
    with Pool(4) as p: rows=p.map(forecast,cases)
    v=pd.DataFrame(sum(rows,[]),columns=keys+['sig']);v.to_csv('pre.csv',index=False)
    freeze('pre.sha','design.py plan.txt predict20.py forward.py records.py model.py observation.py spatial.py vector.cpp relaxer.py smooth.cpp slab.cpp charge.cpp records.npz pre.csv make.py'.split())
    print(len(v))
