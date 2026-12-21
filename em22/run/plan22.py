from seeds22 import *
from predict20 import stamp
import sys
ids=list(range(4000,4128))
def ctx(i):return (i-4000)//4
def inputs22(i):return layout22(i,int(i>=4064))
def options():
    for k,base in [('J2','harm'),('J3','harm'),('E','flat'),('E','mid')]:
        for m in [3,4,5,6,7,8,9,10,12,14]:yield k,base,m,'both'
    for k,base in [('Jlift','harm'),('J2+','harm'),('E+','flat'),('J2','flat'),('E','harm')]:
        for m in [4,6,7,8,10]:yield k,base,m,'both'
    for o in ['te','tm','zhost','zfixed','avg','native']:
        yield 'J2','harm',8,o
    for k in ['first','T','bg']:yield k,'host',0,'both'
opts=list(options())
def output(inp,rec,setting):
    k,base,m,obs=setting
    q=sample(decode(*rec,obs))
    return run22(inp,q,k,base,m)
def record(i):return bank['te'][ctx(i)],bank['tm'][ctx(i)]
def forecast(i):
    inp=inputs22(i);rec=record(i)
    return [(i,*cfg,stamp(output(inp,rec,cfg))) for cfg in opts]
def bench():
    import gc
    gc.disable()
    rng=np.random.default_rng(221316);z=[]
    bs=[cfg for cfg in opts if cfg[3]=='both']
    for cfg in bs:output(inputs22(4000),record(4000),cfg)
    for rep in range(3):
        for i in rng.permutation(ids):
            inp=inputs22(i);rec=record(i);rng.shuffle(bs)
            for cfg in bs:
                t=perf_counter_ns();v=output(inp,rec,cfg)
                z.append([i,*cfg,rep,(perf_counter_ns()-t)/1.e6])
        print('clock',rep,flush=True)
        pd.DataFrame(z,columns=cols+['rep','ms']).to_csv('clock22.csv',index=False)
cols='i k base m obs'.split()
if __name__=='__main__':
    if 'make' in sys.argv:
        from make import capture,physical
        np.savez('records22.npz',**{key:np.array([capture(physical(i,72),tm,3) for i in range(3000,3032)]) for key,tm in [('tm',True),('te',False)]})
    else:
        bank=dict(np.load('records22.npz'))
        if 'bench' in sys.argv:bench()
        else:
            with Pool(6) as pp:rows=sum(pp.map(forecast,ids),[])
            pd.DataFrame(rows,columns=cols+['stamp']).to_csv('pred22.csv',index=False)
            freeze('pred22.sha','plan22.md plan22.py records22.npz slab22.py data22.py local22.py modal22.cpp seeds22.py pred22.csv observe21.py make.py records.py model.py observation.py'.split())
            print('frozen',len(rows),flush=True)
