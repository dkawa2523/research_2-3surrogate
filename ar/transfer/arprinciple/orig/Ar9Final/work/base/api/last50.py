from hold50 import *
from setup50 import attenuation
unseen=[((25,43,61,79),27,29,39,77,16,(23,150)),((33,51,69),39,33,47,84,15,(162,32)),((23,36,49,62),30,25,37,81,12,(10,167))]
devices.extend([make(*v) for v in unseen])
last=[7,8,9]
assert len(devices)==10 and devices==refb.geo
def path(k,n,m):
    kind='post' if k==24 and m==6 else 'base'
    return Path(f'last/{m}/b{k}_{kind}{n}.npz')
def compute(x):
    k,n,m=x;tic=process_time();setup(k)
    G['C47']=design.grids['C47']=(18,15,24,7,m)
    save=path(k,n,m)
    save.parent.mkdir(parents=True,exist_ok=True)
    with redirect_stdout(io.StringIO()):
        trial(k,n,'post' if k==24 and m==6 else 'base',str(save.parent),[devices[j] for j in last])
    t=process_time()-tic
    print(k,n,m,round(t,3),flush=True)
    return [k,n,m,t+float(np.load(save)['ca'])]
def selection():
    tic=process_time()
    rep,_=central()
    assert rep==24
    d={}
    for k in ks[1:]:
        setup(k);d[k]=attenuation(inputs(k)[1]['h'])
    top=sorted(d,key=d.get,reverse=True)[:3]
    return top,process_time()-tic
def main():
    top,se=selection()
    print('selected',top,se,flush=True)
    jobs=[(k,n,m) for k in ks[1:] for n,m in [(10,6),(12,6),(16,6),(10,10)]]
    np.random.default_rng(5005).shuffle(jobs)
    with Pool(5,maxtasksperchild=1) as pool:
        t=pd.DataFrame(pool.map(compute,jobs,chunksize=1),columns='k n m cpu'.split())
    t['selected']=t.k.isin(top);t['setup']=se;t.to_csv('last/times.csv',index=False)
if __name__=='__main__':main()
