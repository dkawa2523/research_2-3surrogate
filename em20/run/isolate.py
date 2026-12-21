"""Switch off S*g in the right hand side; preserve the fine update itself."""
from design import *
from make import physical
from solve import checks
def runone(i):
    inp=inputs(i);c=context(i)
    J,b,L=inp;w=data(A,c);S=inflate(L,w)
    U=inflate(L,physical(c));E,_=spatial.solve_sigma(spatial.current(N,J,b),U,1e-9)
    assert checks(N,J,b,E,U)['res']<1.1e-9
    P=power(E,U)
    Y=np.zeros_like(S,dtype=complex);Y[:2]=plane(J,layer(b,w[0]))
    g=project(Y.copy(),S,1)-Y
    D=Y*S;D[:2]-=w[0]*Y[:2]
    out=[]
    for mode in ['post8','post7','g_only','rhs_only','both']:
        rhs=D+S*g if mode in ('rhs_only','both') else D
        W=low20(10,restrict(10,rhs),S,.01)
        W+=Y
        if mode in ('g_only','both'):W+=g
        project(W,S,8 if mode=='post8' else 7)
        if mode=='both':
            assert norm(W-field(inp,w,primary)[0])/norm(W)<1.e-9
        if mode=='post8':assert norm(W-field(inp,w,('X',10,0,8,0,.01))[0])/norm(W)<1e-9
        H=power(W,S)
        out.append([i,mode,norm(H-P)/norm(P),norm(W-E)/norm(E)])
    return out
if __name__=='__main__':
    with Pool(4) as p:rows=p.map(runone,cases)
    d=pd.DataFrame(sum(rows,[]),columns='i mode P E'.split());d.to_csv('isolate.csv',index=False)
    print(100*d.groupby('mode')[['P','E']].mean())
