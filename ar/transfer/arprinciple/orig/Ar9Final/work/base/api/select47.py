from predict47 import *
import hashlib
idxs=[[0,2,4],[0,1,2,4],[0,2,3,4],[0,1,2,3,4]]
configs=np.array([v for v in product(range(4),repeat=4) if sum(len(idxs[j]) for j in v)==16])
def risk(x):
    z=x[:,[0,2,4]]
    d=contrast(z);mask=label(d)!=0
    L=z.mean(0)[:,-1];s=L[1]/L[0]>(10/7)**3
    y=np.log(curr) if s else 1/curr
    dom=abs(y[-1]-y[0])
    pts=y[[0,2,4]];I=curr[[0,2,4]]
    if s:d=d*L/(I**2)
    err=np.zeros(4)
    for f in d[mask]:
        p=np.polyfit(pts,f,2);r=rootpoly(I,f,s);u=np.log(r) if s else 1/r
        slope=abs(np.polyval(np.polyder(p),u)*(1/r if s else -1/r**2))
        for j,ii in enumerate(idxs):
            err[j]+=np.max(abs(f))*np.prod(abs(u-y[ii])/dom)/max(slope,1.e-10)
    return err
def rule(a):
    R=np.stack([risk(x) for x in a])
    best=1+np.argmin(R[:,1:3],axis=1)
    alloc=configs[np.argmin(R[np.arange(4),configs].sum(1))]
    return R,best,alloc
def options(a):
    R,b,q=rule(a)
    return dict(three=[0]*4,low=[1]*4,high=[2]*4,five=[3]*4,local=b,global4=q)
def make_plan(h):
    t=[]
    for job in jobs(h):
        _,k,g,n,m=job
        u=np.load('pred/%d%d%s%d%s.npz'%job)
        for read in [0,1,2]:
            z=u['V'][...,read,:]
            R,B,Q=rule(z)
            for key,L in options(z).items():
                for j,ix in enumerate(L):
                    w=fitroot(z[j],idxs[ix])
                    for i in range(8):
                        t.append([h,k,g,n,m,read,key,j,i,ix,w[i],label(contrast(z[j]))[i],*R[j]])
    df=pd.DataFrame(t,columns='batch k g n mode read scheme j s ix pred lab R3 Rlo Rhi R5'.split())
    df.to_csv(f'pred/plan{h}.csv',index=False)
    design.lock(f'pred/before{h}.sha256',['select47.py','world47.py','base47.py','predict47.py','plan47.md',f'pred/plan{h}.csv']+[str(p) for p in sorted(Path('obs').glob('*.npz'))]+[str(p) for p in sorted(Path('pred').glob(str(h)+'*.npz'))])
if __name__=='__main__':make_plan(int(sys.argv[1]))
