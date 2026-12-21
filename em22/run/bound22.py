"""Post-hoc test of a priori bound. Construction reads no target fields."""
from roi_forecast import *
def bound(i,n):
    for k,g,p,J,b,D in variants(i,n):
        T,_=g.blocks(p,np.ones(g.d))
        U=g.hf(-g.n*J[:,None]*g.lift(b)*np.linalg.inv(T)[g.uc][:,:,:,-1].transpose(2,0,1),True)
        P=(p*g.h)[None,:,None,None];D=D*g.h[None,:,None,None]
        def proj(a):
            x,y=g.hf(a)
            return norm(g.x*x+g.y*y)
        gamma=np.max(abs(D/P));drive=proj(D*U/np.sqrt(P))
        for mask,w in g.weights().items():
            t=w.copy();t[:-1]=.5*(w[1:]+w[:-1])
            W=np.stack([.5*(t+np.roll(t,1,axis=2-j)) for j in range(2)])
            obs=proj(W*np.sqrt(P)*U);a=obs*drive
            for h in np.r_[2.**np.arange(-10,-6),-2.**np.arange(-10,-6),.25,1.]:
                Q=P+h*D
                c=norm(D*U/np.sqrt(Q))
                # expansion remainder R = -eta A0^-1 D v
                r=2*norm(W*np.sqrt(P)*U)*np.max(abs(D/np.sqrt(P*Q)))*c
                r+=c*norm(W*D*U/np.sqrt(Q))+.5*c*c
                yield [n,i,k,mask,h,a,obs,drive,r,abs(h)*a+h*h*r]
if __name__=='__main__':
    keys='n i drive mask h'.split()
    z=pd.DataFrame([x for n,N in [(24,16),(36,4)] for i in range(N) for x in bound(i,n)],columns=keys+' A obs source rem upper'.split())
    z.to_csv('bound22.csv', index=False)
    q=z.merge(pd.read_csv('roi_raw.csv'),on=keys)
    q['util']=abs(q.signed)/q.upper
    a=q.merge(pd.read_csv('roi_results.csv')[keys[:-1]+['pred','odd']],on=keys[:-1])
    # signed power sensitivity by central difference
    a['ratio']=a.odd*a.scale/a.A
    print('trials',len(q),'max utilization',q.util.max(),'violations',sum(q.util>1+1e-8))
    print(a[a.h>0].groupby(['pred','h']).util.agg(['median','max']))
    b=a.query('pred==1 and h==1/1024');print('linear sensitivity / bound', b.ratio.describe())
    print('left/frontal',a.query('n==24 and drive=="x" and h==1/1024').groupby('mask')[['A','obs','source','util']].median())
