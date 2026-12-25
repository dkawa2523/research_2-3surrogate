from run49 import *
from band49.predict import anchorfit,contrast as ct,label as lab,realroots
def solve_hi(f,l,bq,fn,n=12):
    b=bq[0];ma=Mesh(18,15,1)
    rec=remap(f['h'],ma);t0=list(centre);t0[0]=b
    t0[2]=rt.symbol(op('ax').mesh.diag(1e-12)[0],l)[0,0,0]*.001
    a=[]
    for i in [7.5,13.]:
        u=Lift(scale_rec(rec,i/7.5),t0,n,'C47',ma)
        def residual(x,a,q,base=u.t,owner=u):
            if not owner.trace:fn.last=None
            r=Balance.fun(base,x,a,0.);r[2]+=fn.loss(x);return r
        u.t.fun=residual;a.append(u)
    return a
def estimate_band(v,L,D,name):
    # v=[2,5,9] at 7.,8.5,10,13,17. use exactly 4 currents
    if name in ['fold','plain','omit']:
        ev,r=anchorfit(L,D,v[:,1:],axis='plain' if name=='plain' else 'fold',out='log',anchor=name!='omit')
        g=ev(7.)
    else:
        use=name=='direct'
        y=v[:,[0,2,3,4]] if use else v[:,1:]; I=np.array([7. if use else 8.5,10.,13.,17.])
        z=np.log(I); yy=np.log(y).transpose(1,0,2).reshape(4,-1)
        g=np.exp(np.log(7.)**np.arange(4)@np.linalg.solve(np.vander(z,increasing=True),yy)).reshape(2,9)
        c=np.linalg.solve(np.vander(z,increasing=True),ct(y)*y.mean(0)[:,8,None]/I[:,None]**2)
        r=[np.exp(realroots(c[:,s],np.log(7.),np.log(17.))) for s in range(8)]
    a=ct(g);b=ct(v[:,-1]);l=lab(a,b)
    return g,np.array([[s,a[s],b[s],l[s],len(r[s]),r[s][0] if len(r[s]) else np.nan] for s in range(8)])
def predict_band(k,tag='out49',n=12,serial=False,variant='fold'):
    l,f=inputs(k);t=process_time()
    bq=estimate(f,l,'pair');ax=build(f,l,bq,'ax49',.18)
    W,_=search(ax,base,13)
    sol=build(f,l,bq,'C47',W)
    u=solve_hi(f,l,bq,sol[1],n)
    ca=float(f['ca']+f['ch']);setup=process_time()-t
    V=np.full((4,2,5,9),np.nan);L=np.zeros((4,2));D=np.zeros((4,2,9));r=np.full((4,2,5),np.nan)
    fields=[];rows=[];dt=np.zeros(6)
    for j in range(4):
        for p,d in enumerate(geo[j]):
            tt=process_time()
            i,i0,res,x,P=power(sol,d,W,7)
            L[j,p]=i;D[j,p]=resampled(P,'X')
            dt[0]+=process_time()-tt
        for p,d in enumerate(geo[j]):
            for h,I in enumerate([7.,8.5,10.,13.,17.]):
                if h==0 and (L[j].max()>7 or (serial and variant=='fold')):continue
                if serial and variant=='direct' and h==1 and L[j].max()<7:continue
                tt=process_time()
                m=u[int(h>2)]
                y,b=m.run(d,I);V[j,p,h]=resampled(y,'X');r[j,p,h]=m.trace[-1]
                dt[h+1]+=process_time()-tt
                if not serial and h in [0,2,4]:
                    fields.append((j,p,h,project(np.stack([b,y]),op('F').mesh).astype('f4')))
        if L[j].max()<=7:
            for method in ([variant] if serial else ['fold','direct','plain','omit','log']):
                g,z=estimate_band(V[j],L[j],D[j],method)
                for s,row in enumerate(z):
                    rows.append([k,j,method,*row,*g[:,s]])
    cost=process_time()-t+ca
    print(k,n,variant,'cost',round(cost,4),'setup',setup,'timings',dt.round(3),'max',np.nanmax(r),flush=True)
    fn=tag+f'/band{k}'
    np.savez(fn+'.npz',V=V,L=L,D=D,res=r,cost=cost,dt=dt,ca=ca,setup=setup,W=W)
    pd.DataFrame(rows,columns='k j name s d7 d17 label num root p0 p1'.split()).to_csv(fn+'.csv',index=False)
    if fields:np.savez(fn+'F.npz',**{f'{j}{p}{h}':y for j,p,h,y in fields})
if __name__=='__main__':
    with Pool(2) as pool:pool.map(predict_band,tests)
