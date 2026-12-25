"""Post-hoc verification only. New ray 5 split, no model changes."""
from fresh import *
from truth import one
from concurrent.futures import ProcessPoolExecutor
def jobs():
    x=inputs()[10:12]
    for g in ['M','V']:
        for j,r in enumerate([[1,1,1,0,0],[1,1,0,1,0],[1,1,0,0,1]]):
            for l,a in enumerate(x*r):yield g,100+2*j+l,a
def score():
    subprocess.run(['sha256sum','--quiet','-c','driver.sha256'],check=True)
    r=pd.read_csv('results/newtruth.csv').iloc[5]
    rows=[]
    for g in ['M','V']:
        y=[]
        for gg,i,a in jobs():
            if gg!=g:continue
            d=np.load(ROOT/f'ref/{g}{i}.npz')
            np.testing.assert_allclose(d['a'],a);v=d['y']
            assert np.max(abs(v[1:6]))<2.e-7 and abs(v[7])<2.e-8
            y.append(read_n(d['x'][0]))
        a,b=np.reshape(y,(3,2)).T
        for k,p in [('half',a),('full',b),('H',b-2*a)]:
            t=r[g+k];rows.append([g,k,*p,t-p.sum(),t])
    Z=pd.DataFrame(rows,columns='grid level coil side bottom interaction total'.split())
    Z.to_csv(ROOT/'results/intervention.csv',index=False);print(Z.to_string(index=False))
if __name__=='__main__':
    subprocess.run(['sha256sum','--quiet','-c','driver.sha256'],check=True)
    if len(sys.argv)==1:
        with ProcessPoolExecutor(max_workers=3,mp_context=get_context('fork')) as ex:
            for x in ex.map(one,jobs()):print(x,flush=True)
    score()
