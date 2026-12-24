from mxplan import *
N=24;t=np.arange(N)*2*np.pi/N
rows=[]
for g in ('M','H'):
    em=m.getop(g)
    for j in (0,1,132,133):
        _,h,q,s,p=tests[j]
        phase=np.deg2rad(p)
        weights=2/N*(np.array(GAIN)*[alpha*e**2,e,e])@np.cos(np.arange(1,4)[:,None]*t-np.array([phase,0.,phase])[:,None])
        y=em._circuit(coil(h))[-1]
        v=sum(.5*weights[k]*em.loop(.07,sub*.001,.020,float(phi)) for sub in [q-s,q+s]for k,phi in enumerate(t))
        x=y+perm(em,v).ravel()
        err=np.linalg.norm(x-ext(g,h,q,s,p)[-1])/np.linalg.norm(x)
        assert err<1e-10
        rows.append((g,j,err))
print(rows)
pd.DataFrame(rows,columns='grid case relerr'.split()).to_csv(d/'physical_array.csv',index=False)
