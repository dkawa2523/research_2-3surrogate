"""NumPy inference for stored models. Columns I H P a D S; angles 0,45,90 degrees."""
import numpy as np,sys
from pathlib import Path
from itertools import combinations
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'base'))
from features9 import inputs, basis, drive_avg
phi_grid=(np.arange(32)+.5)*np.pi/16
def eta(q):
    c=np.load(here/'data'/'old.npz')['co']
    x=inputs(q)[:,:4]
    x[:,0]=np.log(q[:,0]/np.sqrt(7.5*15.5))/(.5*np.log(15.5/7.5))
    z=np.c_[np.ones(len(q)),x,x*x,np.stack([np.sqrt(2)*x[:,i]*x[:,j] for i,j in combinations(range(4),2)],axis=1)]
    b=(z@c).reshape(-1,4,12,18)
    return (np.log(drive_avg(np.exp(b[:,0])))-1.)/.75
def predict(q,phi=0,plan='path',aux='self',init='warm',limit='state',fields=False):
    q=np.asarray(q,dtype=float).reshape(-1,6)
    assert phi in [0,45,90] and plan in ('K6','K2','K4','path') and aux in ('current','state','self')
    phi=int(phi)
    if plan=='K6':
        assert init in ('warm','cold') and limit in ('coeff','state')
        folder=here/('guard' if limit=='state' else 'task')
        k=6
        w=np.load(folder/f'{init}{phi}.npz')['w14']
        v=np.load(folder/f'delta{init}{phi}.npz')[aux]
    else:
        assert init=='warm' and aux in ('state','self')
        k=2 if plan=='K2' else (3 if phi==45 and plan=='path' else 4)
        a=np.load(here/'sparse'/f'k{k}_{phi}.npz')
        w,v=a['w'],a[aux]
    T=np.stack([np.ones(32)/np.sqrt(32)]+[f(j*phi_grid)/4 for j in range(1,k+1)for f in (np.cos,np.sin)],axis=1)
    u=inputs(q)
    num=4 if fields else 1
    length=216*(2*k+1)*num
    def full(x):return (x.reshape(-1,2*k+1)@T.T).reshape(len(q),num,12,18,32)
    x=basis(u,35)[:,:29]@w[:,:length]
    if aux=='self':
        g=(np.log(drive_avg(np.exp(full(x)[:,0]).mean(axis=-1)))-1.)/.75
    elif aux=='state':g=eta(q)
    else:g=u[:,0]
    y=full(x+((u[:,5:6]**2)*np.c_[np.ones(len(q)),u[:,1],u[:,4],g])@v[:,:length])
    n=np.exp(y[:,0])
    m=n[:,:4,:9].mean(axis=1)
    f=np.einsum('bij,i->bj',m,np.arange(1,18,2))
    C=f@np.exp(1j*phi_grid)/f.sum(1)*np.exp(-1j*np.deg2rad(phi))
    if not fields:return C
    return dict(C=C,ne_m3=1e17*n,Te_eV=np.exp(.5*y[:,1]),h_m3=1e17*np.exp(y[:,2]),r_m3=1e17*np.exp(y[:,3]))
def verify():
    import csv
    chunks={}
    for row in csv.DictReader((here/'scores'/'trace.csv').open()):
        key=row['ds'],int(row['phi']),row['plan'],row['aux']
        chunks.setdefault(key,[]).append(complex(float(row['J']),float(row['imag'])))
    count=0;err=0.
    for (ds,p,k,a),c in chunks.items():
        q=np.loadtxt(here/'data'/(ds+'.csv'),delimiter=',',skiprows=1)
        model=predict(q,p,k,a,limit='coeff')
        err=max(err,float(np.max(abs(model-c))))
        count+=len(c)
        assert np.max(abs(predict(q[:2],p,k,a,limit='coeff',fields=True)['C']-model[:2]))<1e-12
    assert err<1.e-12 and count==7776
    print('NumPy verification',count,err)
if __name__=='__main__':
    if '--test' in sys.argv:verify()
    else:print(predict([[11.5,30.65,3.02,.331,46.58,3.8]],45))
