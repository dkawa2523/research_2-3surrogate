from roi_forecast import *
import sys
ids=list(range(60,68));hs=2.**np.arange(-10,-2)
def cases():
    for i in ids:
        g,p,J,b,D=shape(i);L=np.stack([J[1].T,J[0].T])
        T,_=g.blocks(p,np.ones(g.d))
        def u(src):return g.hf(-g.n*src[:,None]*g.lift(b)*np.linalg.inv(T)[g.uc][:,:,:,-1].transpose(2,0,1),True)
        for k in ('zero','constant','sqrt','linear','square'):
            for h in hs:
                e=dict(zero=0,constant=.125,sqrt=np.sqrt(h),linear=h,square=h*h)[k]
                U=u(J+e*L)
                for m,w in dict(g.weights(),map=None).items():
                    z=g.testdiv(U,p,w) if m!='map' else np.nan
                    pred=2 if m in ('all','lower') else (1 if m!='left' else dict(zero=2,constant=1,sqrt=1.5,linear=2,square=2)[k])
                    yield [i,k,h,e,m,z,pred]
def work(i):
    g,p,J,b,D=shape(i);L=np.stack([J[1].T,J[0].T])
    z,x,y=np.ogrid[:g.d,:g.n,:g.n]
    G=Green(g,p,np.full(g.d,2.6))
    phase=np.random.default_rng(8908+i).uniform(-np.pi,np.pi,3)
    A=.97*np.sin(2*np.pi*(z+.5)/g.d+.28)+.75*np.cos(2*np.pi*x/g.n+phase[0])*np.sin(2*np.pi*y/g.n+phase[1])+.43*np.sin(2*np.pi*(x+y)/g.n+phase[2])
    rows=[]
    for h in hs:
        fields=[];mx=0
        for sign in [-1,1]:
            S=np.broadcast_to(G.B,(3,g.d,g.n,g.n)).copy()
            S[:2]+=h*D*g.h[:,None,None];S[2]+=sign*A
            # Field linearity. Solve only the two basis drives at scoring.
            (X,r),(Y,t)=[ref(G,F,b,S,2e-13) for F in [J,L]];mx=max(mx,r,t)
            fields.append((X,Y,S))
        for a in plan[(plan.i==i)&(plan.h==h)].drop_duplicates('k').itertuples():
            d=[]
            for eps in [a.e,-a.e]:
                u,v=[g.power(X+eps*Y,S) for X,Y,S in fields]
                d.append((u-v,norm(u)+norm(v),u+v))
            for m,w in dict(g.weights(),map=None).items():
                gap=np.array([norm(x)/sc if w is None else abs((x*w).sum())/(s*w).sum() for x,sc,s in d])
                x,y=[(a[0]*w).sum() if w is not None else np.nan for a in d]
                rows.append([i,a.k,h,m,np.sqrt(np.mean(gap**2)),abs(x-y)/2,abs(x+y)/2,mx])
    return rows
def report(s):
    r=s.pivot(index=['i','k','mask'],columns='h',values='gap')
    a=plan.query('h==@hs[0]').set_index(['i','k','mask'])[['pred']].copy()
    a['slope']=np.log2(r[hs[1]]/r[hs[0]])
    a['larger']=np.log2(r[hs[-1]]/r[hs[-2]])
    a.to_csv('cross_results.csv')
    print(a.groupby(['k','mask']).agg({'pred':'mean','slope':['median','min','max'],'larger':'median'}).round(5).to_string())
    print('max residual',s.res.max())
if __name__=='__main__':
    if 'plan' in sys.argv:
        pd.DataFrame(cases(),columns='i k h e mask indicator pred'.split()).to_csv('cross_plan.csv',index=False)
        freeze('cross.sha','cross_plan.csv cross.md cross.py roi_forecast.py slab22.py'.split())
    else:
        check('cross.sha');plan=pd.read_csv('cross_plan.csv')
        if 'read' in sys.argv:report(pd.read_csv('cross_raw.csv'))
        else:
            with Pool(4) as pp:s=pd.DataFrame(sum(pp.map(work,ids),[]),columns='i k h mask gap odd even res'.split())
            s.to_csv('cross_raw.csv',index=False);report(s)
