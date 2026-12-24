from mxplan import *
def solve(g,pt):
    i,h,q,s,p=pt;em=m.getop(g);a=ext(g,h,q,s,p);old=em._circuit;em.last=None
    em._circuit=lambda _:a
    try:
        x,z=m.forward(17,lambda n:loss(n,0.),coil(h),i,g,1.e-10)
        assert max(z[1:6])<2.e-7 and z[7]<2.e-8 and not em.failures
        return x,z
    finally:em._circuit=old;em.last=None
def ref(job):
    g,j=job;path=raw/f'{g}{j:03}.npz'
    if path.exists():return 'cached'
    tic=time.process_time();x,z=solve(g,tests[j])
    np.savez_compressed(path,fields=x,stat=z,pt=tests[j],cpu=time.process_time()-tic)
    return f'{g} {j} {time.process_time()-tic:.3f}'
if __name__=='__main__':
    jobs=[(G,j)for j in range(len(tests))]
    jobs+= [('H',j) for j in range(len(tests)) if j//(len(curr)*2) in (2,5,8,11)]
    batch(ref,jobs,int(sys.argv[1]))
