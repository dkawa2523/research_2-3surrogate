"""Surrogate-only additive counterfactuals, not independent 3D solves."""
from fresh import *
from audit import location
def run():
    rows=[];rr=[]
    for tag,A,T,n in [('new',inputs(),pd.read_csv('results/newtruth.csv'),70),('main',A0(),pd.read_csv('results/rays.csv'),0)]:
        V=np.stack([np.load(ROOT/f'ref/V{i+n}.npz')['x'][0] for i in range(len(A))])
        region=location(V)
        for k in ('state','Taylor5','pure_cubic'):
            def predict(a):
                if k=='state':return np.exp(list(predict_tail(a,k))[-1][-1]()[:,0])
                if k=='Taylor5':return np.exp(taylor(a,5)[:,0])
                return np.exp(pred(*last(k),a)[:,0])
            N=predict(A);d=location(N)
            Z=read_n(N)
            drivers=[read_n(predict(A*r)) for r in [[1,1,1,0,0],[1,1,0,1,0],[1,1,0,0,1]]]
            L=np.array([*drivers,Z-sum(drivers),Z]).T
            for i in range(len(T)):
                for tt,U in zip(['half','full','H'],[L[2*i],L[2*i+1],L[2*i+1]-2*L[2*i]]):
                    v=T['V'+tt][i]
                    rows.append([k,tag,i,tt,*U,v,abs(sum(U[:3])-v),abs(U[4]-v)])
                ix=np.unravel_index(abs(d[i]).argmax(),(3,3));jx=np.unravel_index(abs(region[i]).argmax(),(3,3))
                rr.append([k,tag,i,*ix,*jx,ix==jx,np.linalg.norm(d[i]-region[i])/np.linalg.norm(region[i]),*d[i].ravel(),*region[i].ravel()])
    p=pd.DataFrame(rows,columns='model grp id level coil side bottom interaction total truth add_err full_err'.split())
    q=pd.DataFrame(rr,columns='model grp id z r zV rV agree rel'.split()+[k+str(i) for k in ('pred','ref') for i in range(9)])
    p.to_csv('results/driver.csv',index=False);q.to_csv('results/locations.csv',index=False)
    print(p.query('grp=="new" and id==5').round(4).to_string(index=False))
    print(p.query('grp=="new" and level=="H"').groupby('model').mean(numeric_only=True).round(5).to_string())
    print(q.query('grp=="new"').groupby('model')[['agree','rel']].mean())
    print(p.query('grp=="main" and id>=16 and level=="H" and model=="state"').round(3))
if __name__=='__main__':run()
