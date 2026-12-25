from choose48 import *
from score43 import project
from compare46 import errfield
shapes=[make(*p) for p in pars]
ws=np.array([.54,.72,.90]);amp=np.array([8.5,10.,13.,17.])
def vert(y):
    a,b,c=np.array(y);h=a-2*b+c
    if h<=0:return np.nan,np.nan
    u=(a-c)/(2*h)
    if abs(u)>1:return np.nan,np.nan
    return b-h*u*u/2,.72+.18*u
def root(v):
    d=contrast(v);out=np.full((8,3),np.nan)
    for i,ids in enumerate([[0,1,2,3],[0,2,3],[0,1,3]]):
        for s in range(8):out[s,i]=rootpoly(amp[ids],d[s,ids],False)
    return out,label(d)
def readout(v,z):
    w=v.copy()
    w[1,:,:8]=v[0,:,:8]+(contrast(v)+contrast(z)-contrast(v)[:,1:2]).T*v.mean(0)[:,-1:]/100
    return w
def prediction(v,z):
    a=[root(u) for u in (v,readout(v,z[0]),readout(v,z[1]))]
    r,l=map(np.stack,zip(*a))
    dx=np.abs(r[1,:,0]-r[2,:,0])
    dr=np.abs(r[1:,:,1:]-r[1:,:,:1]).max(axis=(0,2))
    good=(l[1]==l[2])&(l[1]!=0)&(dx<=.020)&(dr<=.020)
    return r,l,good
def init():
    op.cache_clear();design.solver.cache_clear();weights.cache_clear();matrices.cache_clear()
def forecast(k,b,n=12,save='hold'):
    init()
    f=dict(np.load(f'base48/record{k}.npz'));t=process_time()
    s,c=low(f,k)
    a,_,_=prep(k,'C47',n,'pair','base48')
    m=Mesh(22,15,40);em=[FastEM(m,7,6),Poly(m,10,6,8)]
    t1=process_time()
    V=np.zeros((4,2,4,9));Z=np.zeros((4,2,2,1,9));L=np.zeros((4,2,3))
    tr=np.zeros((4,2,4));fields=[];R=[];labs=[];acc=[];tim=np.zeros(5)
    for h,j in enumerate(range(b*4,4*b+4)):
        for p,d in enumerate(shapes[j]):
            tt=process_time()
            i,i0,q,x,P=power(s,d,.72,7);L[h,p]=i,i0,q
            tim[0]+=process_time()-tt
            for m1,current in enumerate(amp):
                u=a[2 if m1<2 else 1]
                tt=process_time();P,y=u.run(d,current)
                V[h,p,m1]=resampled(P,'X');tr[h,p,m1]=u.trace[-1]
                tim[1]+=process_time()-tt
                if m1==1:
                    tt=process_time();nu,T=liftstate(u.last_x)
                    for ix,em0 in enumerate(em):
                        em0.last=None;P1=em0.field(nu,T,gas,d,current)[0]
                        Z[h,ix,p,0]=reduce(em0.mesh,P1)
                    tim[2]+=process_time()-tt
                if m1!=2:
                    tt=process_time();fields.append(project(np.stack([y,P]),op('F').mesh).astype('f4'));tim[4]+=process_time()-tt
        tt=process_time();r,l,good=prediction(V[h],Z[h]);R.append(r);labs.append(l);acc.append(good);tim[3]+=process_time()-tt
    cost=process_time()-t+f['ca']+f['ch']-tim[4]
    print('main',k,b,n,round(cost,3),round(t1-t,3),np.round(tim,3),np.sum(np.abs(labs),axis=(0,2)),np.sum(acc),flush=True)
    np.savez(f'{save}/main{k}{b}n{n}.npz',R=R,l=labs,acc=acc,V=V,Z=Z,L=L,tr=tr,cost=cost,setup=t1-t,timing=tim,F=fields)
def lowcases(k):
    f=dict(np.load(f'base48/record{k}.npz'))
    for mode in ['pair','mid']:
        init();s,c=low(f,k,mode=mode)
        out=[];em=[op('X'),Poly(op('X').mesh,10,6,8)]
        for j,p in np.ndindex(8,2):
            d=shapes[j][p]
            for w in ws:
                t=process_time();i,i0,q,x,P=power(s,d,w,7);dt=process_time()-t
                shifts=[rfcorrect(x,g,d,w)[0] for g in em]
                out.append([k,j,p,w,i,i0,q,*shifts,dt,c])
        pd.DataFrame(out,columns='k j p w C frozen trace X P cpu prep'.split()).to_csv(f'hold/{mode}{k}.csv',index=False)
        print(k,mode,'done',flush=True)
def direct(k,b,n=8):
    init();a,c,_=prep(k,'X',n,'pair','base48');t1=process_time()
    v=np.empty((4,2,5,9));tr=np.zeros((4,2,5));R=[];L=[]
    for h,j in enumerate(range(b*4,b*4+4)):
        for p,d in enumerate(shapes[j]):
            for i,I in enumerate([7,*amp]):
                u=a[[0,2,2,1,1][i]];P,y=u.run(d,I)
                v[h,p,i]=reduce(u.op.m,P);tr[h,p,i]=u.trace[-1]
        r,l=root(v[h,:,1:]);R.append(r);L.append(l)
    cost=process_time()-t1+c
    print('direct',k,b,cost,flush=True)
    np.savez(f'hold/direct{k}{b}.npz',R=R,l=L,V=v,tr=tr,cost=cost)
def lock():
    ls=[str(p) for p in sorted(Path('hold').glob('*')) if p.suffix in ('.csv','.npz')]
    assert len(ls)==12
    design.lock('hold/before.sha256',['medium48.py','core48.py','propose48.py','plan48.md','choose48.py']+[str(p) for p in sorted(Path('base48').glob('*.npz'))]+ls)
if __name__=='__main__':
    with Pool(4) as pl:
        pl.starmap(forecast,product(range(2),range(2)))
        pl.map(lowcases,range(2))
        pl.starmap(direct,product(range(2),range(2)))
    lock()
