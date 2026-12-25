from frozen import *
import subprocess
def choose_dispute():
    rng=np.random.default_rng(81622)
    A=rng.uniform([-.97,-.97,.36,-1.,.68],[.97,.97,1.,.66,1.],(2048,5))
    forecasts={}
    for k in ['warm_goal','warm_cubic','warm_state']:
        C,ix=last(k)
        def scan(t):return np.concatenate([fast(C,ix,r*[1,1,t,t,t]) for r in np.array_split(A,32)])
        forecasts[k]=[scan(.5),scan(1.)]
    keys=[]
    u,v=forecasts['warm_goal']
    for k in ['warm_cubic','warm_state']:
        f,g=forecasts[k]
        for s1,s2 in it.product([1,-1],repeat=2):
            ok=(np.minimum(abs(f),abs(u))>.1)&(u*f>0)&(v*g<0)&(A[:,0]*s1>0)&(A[:,1]*s2>0)
            if np.any(ok):
                j=np.argmax(np.where(ok,np.minimum(abs(v),abs(g)),-1))
                keys.append([k,j,*A[j],u[j],v[j],f[j],g[j]])
    p=pd.DataFrame(keys,columns='opponent index q b d s v goal_half goal_full other_half other_full'.split())
    p.to_csv('dispute.csv',index=False)
    print(p.round(4).to_string(index=False))
def cases():
    p=pd.read_csv(ROOT/'dispute.csv')
    for ix,r in p.drop_duplicates('index').iterrows():
        a=r['q b d s v'.split()].to_numpy(dtype=float)
        for j,t in enumerate([.5,1.]):yield ix,j,a*[1,1,t,t,t]
def verify():
    from truth import one
    subprocess.run(['sha256sum','--quiet','-c','extra.sha256'],check=True)
    jobs=[(g,50+2*ix+j,a) for g in ('M','V') for ix,j,a in cases()]
    with get_context('fork').Pool(3,maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(one,jobs):print(r,flush=True)
def assess():
    p=pd.read_csv(ROOT/'dispute.csv')
    z={}
    for ix,j,a in cases():
        idx=int(p.loc[ix,'index'])
        for g in ['M','V']:
            with np.load(ROOT/f'ref/{g}{50+2*ix+j}.npz') as f:
                np.testing.assert_allclose(f['a'],a)
                assert np.max(abs(f['y'][1:6]))<2.e-7 and abs(f['y'][7])<2.e-8
                z[idx,j,g]=read_n(f['x'][0])
    for j,q in enumerate(['half','full']):
        for g in ['M','V']:p[g+q]=[z[id0,j,g] for id0 in p['index']]
    p['stable']=np.logical_and.reduce([(p['M'+s]*p['V'+s]>0)&(abs(p['V'+s])>abs(p['M'+s]-p['V'+s])) for s in ['half','full']])
    for tag in ['goal','other']:
        p[tag+'_right']=(p[tag+'_half']*p[tag+'_full']*p.Vhalf*p.Vfull>0)
    p.to_csv('results/dispute.csv',index=False)
    print(p.round(4).to_string(index=False))
if __name__=='__main__':
    if len(sys.argv)==1:choose_dispute()
    elif sys.argv[1]=='verify':verify()
    else:assess()
