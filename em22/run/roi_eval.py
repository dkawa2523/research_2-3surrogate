from roi_forecast import *
def one(t):
    n,i=t;rows=[]
    for k,g,p,J,b,D in variants(i,n):
        z=(np.arange(g.d)+.5)/g.d
        gs=[Green(g,p,2.6+a*1.4*np.sin(2*np.pi*z+.28)) for a in (1,-1)]
        for h in [0.,1/1024,-1/1024,1/512,-1/512,1/256,-1/256,1/128,-1/128,.25,1.]:
            out=[];res=[]
            for G in gs:
                S=np.broadcast_to(G.B,(3,g.d,n,n)).copy()
                S[:2]+=h*D*g.h[:,None,None]
                E,r=ref(G,J,b,S,1.e-13 if abs(h)<.1 else 1.e-11)
                out.append(g.power(E,S));res.append(r)
            for w,m in dict(g.weights(),map=None).items():
                x,y=out if m is None else [(o*m).sum() for o in out]
                y0=norm(x)+norm(y)
                gap=norm(x-y)/y0
                rows.append([n,i,k,w,h,gap,((x-y) if m is not None else np.nan),y0,max(res)])
    return rows
def report(d):
    keys=['n','i','drive','mask']
    r=pd.read_csv('roi_plan.csv').set_index(keys)
    t=d.pivot(index=keys,columns='h',values='gap')
    print('max baseline gap, residual',t[0].max(),d.res.max())
    def both(h):return np.sqrt((t[h]**2+t[-h]**2)/2)
    r['slope']=np.log2(both(1/512)/both(1/1024))
    r['slope2']=np.log2(both(1/256)/both(1/512))
    r['gsmall']=both(1/1024)
    r['gquarter']=t[.25];r['gstrong']=t[1.]
    r['meas']=np.where(r.gsmall<1e-11,0,1+(r.slope>=1.5).astype(int))
    v=d.pivot(index=keys,columns='h',values='signed')
    w=d.pivot(index=keys,columns='h',values='scale')
    h=1/1024
    r['odd']=abs(v[h]-v[-h])/(2*h*w[0])
    r['even']=abs(v[h]+v[-h]-2*v[0])/(2*h*h*w[0])
    r.to_csv('roi_results.csv')
    print(r.groupby(['n','drive','mask']).agg({'slope':['min','median','max'],'meas':'mean','gsmall':'min','gstrong':'median'}).to_string())
    print('mismatch',r.loc[r.pred!=r.meas].head(10))
if __name__=='__main__':
    check('roi.sha')
    with Pool(4) as pool:out=pool.map(one,[(n,i) for n,b in [(24,16),(36,4)] for i in range(b)],chunksize=1)
    d=pd.DataFrame(sum(out,[]),columns='n i drive mask h gap signed scale res'.split())
    d.to_csv('roi_raw.csv',index=False);report(d)
