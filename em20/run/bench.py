from design import *
import gc
def times():
    gc.disable()
    ts=list(grid())
    for i in cases:
        inp=inputs(i);c=context(i)
        if i==400:
            for t in ts:predict(inp,A,c,t)
        rng=np.random.default_rng(202080+i)
        for rep in range(3):
            rng.shuffle(ts)
            for t in ts:
                start=perf_counter_ns();x=predict(inp,A,c,t);end=perf_counter_ns()
                yield (i,'both',*t,rep,(end-start)/1e6)
if __name__=='__main__':
    check('pre.sha')
    df=pd.DataFrame(times(),columns=keys+['rep','ms'])
    df.to_csv('timing.csv',index=False)
    print(df.query('n==10 and tol==.01').groupby(['k','m']).ms.median().unstack())
