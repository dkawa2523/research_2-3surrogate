from data22 import *
from make import physical,capture
def trial(i):
    c=2000+i//4;inp=layout22(i);J,b,lab=inp
    xt,xz=[capture(physical(c,72),tm,3) for tm in [False,True]]
    w=sample(physical(c));S=medium(lab,w)
    E,_=ref(Green(g,w[0],w[3]),J,b,S)
    y=g.power(E,S)
    rows=[]
    for kind in ['J2','J3','Jlift','E']:
        for base in ['host','mid','avg','flat']:
            for m in [2,4,6,8,12]:
                s=perf_counter_ns();h=result(inp,xt,xz,kind,base,m)
                rows.append([i,kind,base,m,(perf_counter_ns()-s)/1e6,100*norm(h-y)/norm(y)])
    return rows
if __name__=='__main__':
    with Pool(4) as p:d0=pd.DataFrame(sum(p.map(trial,range(16)),[]),columns='i k base m ms P'.split())
    d0.to_csv('pilot22.csv',index=False)
    print(d0.groupby(['k','base','m']).P.mean().unstack().round(4))
    print(d0.groupby(['k','m']).ms.median().unstack().round(3))
