from pilot22 import *
from seeds22 import *
def test(i):
    c=2000+i//4;inp=layout22(i);J,b,lab=inp
    xt,xz=[capture(physical(c,72),tm,3) for tm in [False,True]]
    w=sample(physical(c));S=medium(lab,w)
    E,_=ref(Green(g,w[0],w[3]),J,b,S)
    y=g.power(E,S)
    q=sample(decode(xt,xz));S=medium(lab,q)
    rows=[]
    for k in ['J2','E','J2+','E+']:
        for base in ['harm','mid','host','flat']:
            for m in [3,4,5,6,7,8]:
                start=perf_counter_ns()
                h=run22(inp,q,k,base,m-int('+' in k))
                rows.append([i,k,base,m,100*norm(h-y)/norm(y),(perf_counter_ns()-start)/1e6])
    return rows
if __name__=='__main__':
    with Pool(2) as p:d0=pd.DataFrame(sum(p.map(test,range(16)),[]),columns='i k base m P ms'.split())
    d0.to_csv('pilot3.csv',index=False)
    print(d0.groupby(['k','base','m']).P.mean().unstack().round(4))
    print(d0.groupby(['k','m']).ms.median().unstack().round(3))
