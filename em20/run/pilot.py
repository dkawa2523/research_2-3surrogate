from predict20 import *
from make import physical
def candidates():
    for k in ['L','D','M','X']:
        for n in (8,10,12):
            for m in [0,2,-2,5,-5]:yield k,n,8,m,.01
if __name__=='__main__':
    A=dict(np.load('records.npz'));out=[]
    for c in range(4):
        for i in range(300+4*c,304+4*c):
            inp=inputs(i)
            J,b,tags=inp;S=inflate(tags,physical(c))
            E,r=spatial.solve_sigma(spatial.current(N,J,b),S,tol=1e-9)
            P=power(E,S)
            for t in candidates():
                q=perf_counter_ns();W,U=solve20(inp,data(A,c),t)
                H=power(W,U)
                ms=(perf_counter_ns()-q)/1e6
                out.append([i,*t,ms,norm(W-E)/norm(E)*100,norm(H-P)/norm(P)*100])
    v=pd.DataFrame(out,columns='i k n s m tol ms e p'.split());v.to_csv('pilot.csv',index=False)
    print(v.groupby(['k','n','m']).mean().p.unstack().round(3))
    print(v.groupby(['k','n','m']).ms.median().unstack().round(3))
