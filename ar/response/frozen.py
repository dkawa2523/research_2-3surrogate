"""All surrogates frozen before verification, no import of roots."""
from pick import *
import hashlib
arms=['warm_goal','warm_state','warm_fixed','warm_cubic','pure_goal','pure_cubic']
def digest(X):return hashlib.sha256(np.ascontiguousarray(X)).hexdigest()
def trial(A):
    for k in arms:
        for j,C,ix,row in load(k,151):
            yield k,j,int(row[1]),row[2],lambda C=C,ix=ix:pred(C,ix,A)
    s=np.vstack([np.load(ROOT/'models/T1.npz')['stats'],np.load(ROOT/'models/high.npz')['stats']])
    for p,count,cpu in s:
        yield 'Taylor',int(p),int(count),cpu,lambda p=p:taylor(A,int(p))
def label(t):return ''.join('qbdsv'[j] for j in t)
def table(A):
    rows=[]
    for arm in arms:
        z=np.load(ROOT/f'models/{arm}_151.npz')
        np.testing.assert_array_equal(z['A'],design(151))
        assert np.linalg.norm(A[:,None]-z['A'],axis=2).min()>.025
        for m,j,h,s,n in z['stat']:
            t=high[int(m)][int(h)]
            rows.append([arm,int(m),int(j),label(t),s,n])
    return pd.DataFrame(rows,columns='arm mode rank feature score norm'.split())
def symmetry():
    # Only three historical, exactly representable on-axis inputs.
    a=np.column_stack([nodes()[:3,0]/.82,np.zeros((3,4))])
    a=np.vstack([a,[0.,.6,0.,0.,0.],[0.,-.6,0.,0.,0.]])
    rows=[]
    for k,j,_,__,f in trial(a):
        if j!=15 and k!='Taylor':continue
        X=f();n=np.exp(X[:,0])
        for i,c in enumerate(n):
            r=np.arange(18)+.5
            norm=lambda x:np.sqrt(np.sum(x*x*r[None,:,None]))
            rows.append([k,j,i,a[i,0],100*norm(c-c.mean(-1,keepdims=True))/norm(c),float(read_n(c))])
    return pd.DataFrame(rows,columns='arm step id q leak C'.split())
def deletion(A):
    # Fixed coefficients; remove new terms grouped by angular channel or physical input.
    out=[]
    for key in ['warm_goal','warm_state','warm_fixed']:
        C,ix=last(key)
        groups=['none','all','m0','m1','m2to5','q','b','d','s','v','sv','v3','s3']
        for g in groups:
            c=[k.copy() for k in C]
            for m,L in enumerate(ix):
                for j,t in enumerate(L):
                    if len(t)<=3:continue
                    ok=(g=='all' or (g=='m0' and m==0) or (g=='m1' and m==1) or (g=='m2to5' and m>=2)
                        or (g in ['q','b','d','s','v'] and g in label(t))
                        or (g=='sv' and 3 in t and 4 in t)
                        or (g=='v3' and t.count(4)>=3) or (g=='s3' and t.count(3)>=3))
                    if ok:c[m][j]=0.
            u=fast(c,ix,A)
            for i,(a,b) in enumerate(zip(u[::2],u[1::2])):out.append([key,g,i,a,b,b-2*a])
    return pd.DataFrame(out,columns='arm omit ray half full H'.split())
def main():
    A=A0()
    print('dist',np.linalg.norm(A[:,None]-design(151),axis=-1).min())
    assert np.allclose(A[:32],np.loadtxt('fixed.csv',delimiter=','))
    table(A).to_csv('selected.csv',index=False)
    symmetry().to_csv('axis.csv',index=False)
    deletion(A).to_csv('intervention.csv',index=False)
    fees=float(bank()['cpu']);rows=[];preds=[]
    for k,j,calls,secs,f in trial(A):
        tic=time.process_time()
        X=f();N=np.exp(X[:,0]);T=np.exp(.5*X[:,1]);c=read_n(N)
        dt=time.process_time()-tic
        assert np.isfinite(X).all()
        paid=secs+dt+(0 if k.startswith('pure') else fees)
        rows.append([k,j,calls,secs,dt,paid,digest(X)])
        for (ray,group,t,a),u in zip(tests(),c):preds.append([k,j,ray,group,t,*a,u])
    pd.DataFrame(rows,columns='arm step calls train infer total sha'.split()).to_csv('budget.csv',index=False)
    pd.DataFrame(preds,columns='arm step ray group t q b d s v C'.split()).to_csv('pred.csv',index=False)
if __name__=='__main__':main()
