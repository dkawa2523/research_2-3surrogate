"""Cellwise A, no radial expansion. Diagnostic after the fixed power challenge."""
from power43 import *
import scipy.optimize as sco
def eliminate(x,h,g='ax'):
    m=op(g).mesh
    t=params(np.insert(h,2,0));B,k,_,D,gam=t
    n,T,P,u=x
    W=surface(m,t)
    S,a,b,L=factors(n,T,u,t)
    Y=S-u*L-(D*m.div(m.faces(u))+W*u)/m.v
    r=spsolve(graph(m,D*m.g,W+m.v*(L+a+b)),(m.v*(B*S+a*u-Y)).ravel()).reshape(m.shape)
    return Y*.001,r
def recover(X,g='ax'):
    m=op(g).mesh
    def residual(h):
        (y,r),(z,s)=[eliminate(x,h,g) for x in X]
        return (m.sv/np.sqrt(m.vol)*(y*s-z*r)/(55*X[0,3]*X[1,3])).ravel()
    w=sco.least_squares(residual,np.zeros(4),bounds=(-1,1),ftol=1e-14,xtol=1e-14,gtol=1e-14)
    h=w.x; y,r=eliminate(X[0],h,g)
    t=list(params(np.insert(h,2,0))); t[2]=y/r
    return t,w
def alternate(X,t,g):
    h=np.delete((np.asarray([t[0],t[1],0.,*t[3:]])-centre)/half,2)
    m=op(g).mesh
    for beta in np.arange(.5,.611,.01):
        x=h.copy(); x[0]=(beta-.5)/.2
        y,r=eliminate(X[0],x,g);A=y/r
        print('alias',round(beta,3),A.min(),A.max(),(m.v*A).sum()/m.vol,r.min(),(r/X[0,3]).max())
def obs(g):
    t=newlaw(g)
    a=process_time()
    X=np.array([compute(t,*shots[i],g)[0] for i in [2,1]])
    b=process_time();u,w=recover(X,g);c=process_time()
    print('known',t[:2],t[3:],t[2].min(),t[2].max())
    print('learned',u[:2],u[3:],u[2].min(),u[2].max(),'max A error',abs(t[2]-u[2]).max(),w.cost,np.linalg.svd(w.jac,compute_uv=False),'CPU',b-a,c-b)
    np.savez('spatial/'+g+'.npz',X=X,A=u[2],th=[u[0],u[1],0.,*u[3:]],cpu=[b-a,c-b])
    alternate(X,t,g)
def run(job):
    j,k=job;d=sets[j][k];ret=[]
    z=np.load('spatial/ax.npz')
    for name in ['constant','variable']:
        t=infer(z['X']) if name=='constant' else [*z['th'][:2],z['A'],*z['th'][3:]]
        for w in watts:
            start=process_time()
            y,b=mean_compute(t,d,6.,'ax',target=w)
            ret.append([name,j,k,w,b[-1],process_time()-start,max(b[1:6])])
    return ret
def score():
    z=np.load('spatial/ax.npz');t0=process_time();t=infer(z['X']);extra=process_time()-t0
    rec=pd.read_csv('spatial/pred.csv')
    bef,F,X=[pd.read_csv('power/'+g+'.csv').query('i==1') for g in ['before','F','X']]
    def event(z):return (z[:,0]>6)&(z[:,1]<6)&(z[:,2]>6)
    f,x=[df.I.values.reshape(-1,3) for df in [F,X]]
    st=event(f)==event(x)
    out=[]
    for name,data,fix in [('single',bef,.116949),('constant',rec[rec.i=='constant'],z['cpu'][0]+extra),('variable',rec[rec.i=='variable'],sum(z['cpu']))]:
        p=data.I.values.reshape(-1,3);e=abs(p-x)
        out.append([name,*e.mean(0),e.mean(),sum(st&(event(x)!=event(p))),sum(st&event(x)&event(p)),sum(st&~event(x)&event(p)),sum(st&event(x)&~event(p)),(p>x).sum(),data.cpu.sum()+fix])
    df=pd.DataFrame(out,columns='method low middle high mae errors tp fp fn over cpu'.split())
    print(df.to_string(index=False));df.to_csv('spatial/results.csv',index=False)
if __name__=='__main__':
    if 'obs' in sys.argv:
        for g in ['ax','ax2','ax3']:obs(g)
    if 'pred' in sys.argv:
        with Pool(4) as pl:ls=sum(pl.map(run,product(range(8),range(2))),[])
        pd.DataFrame(ls,columns=cols).to_csv('spatial/pred.csv',index=False)
    if 'score' in sys.argv:score()
