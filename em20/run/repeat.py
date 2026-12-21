from design import *
from time import process_time_ns
import gc
def timings():
    tx=[primary,fast,('X',10,0,8,0,.01),('M',12,0,8,0,.01),('V',10,1,7,0,.01),
        ('V',10,1,7,3,.01),('X',12,0,8,3,.01),('M',14,0,8,0,.01),('B',12,1,7,3,.01)]
    rng=np.random.default_rng(2874)
    gc.disable()
    for i in cases:
        inp=inputs(i);c=context(i)
        if i==400:
            for t in tx:predict(inp,A,c,t)
        for rep in range(5):
            rng.shuffle(tx)
            for t in tx:
                a=process_time_ns();q=perf_counter_ns()
                H=predict(inp,A,c,t)
                r=perf_counter_ns();b=process_time_ns()
                yield (i,*t,rep,(r-q)/1e6,(b-a)/1e6)
if __name__=='__main__':
    d=pd.DataFrame(timings(),columns=['i']+keys[2:]+['rep','ms','cpu'])
    d.to_csv('repeat.csv',index=False)
    print(d.groupby(keys[2:])[['ms','cpu']].median())
