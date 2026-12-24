"""Validation-only 2D and discretization. Test labels are not passed to fitters."""
from mxaxis import *
def axis_check():
    points=np.unique(tests[:,:2],axis=0)
    file=raw/'axis.npz'
    if not file.exists():
        t=time.process_time();ax,solve=rs.setup(G,0.,True)
        vals=np.stack([solve(media,coil(h),i,'53',tol=1e-10)[0][0][...,0] for i,h in points])
        np.savez(file,pts=points,log=vals,cpu=time.process_time()-t)
    f=np.load(file)
    assert np.allclose(f['pts'],points)
    x=f['log']
    def err(q,y):
        w=np.arange(q.shape[-1])+.5
        return np.mean(np.sqrt(np.sum((q-y)**2*w,axis=(1,2))/np.sum(y**2*w,axis=(1,2))))
    res=[]
    for n,l in ((1,1),(5,1),(9,1),(3,3),(5,5),(10,10)):
        a=np.load(d/f'ax{n}_{l}.npz');y=predict(points,n,l,a['w'])
        res.append([n,l,float(a['cost']),err(np.exp(y[:,0]),np.exp(x[:,0])),err(np.exp(y[:,1]/2),np.exp(x[:,1]/2)),np.sqrt(np.mean((x-y)**2))])
    t=pd.DataFrame(res,columns='NI NH CPU n T log'.split())
    t.to_csv(d/'axis_check.csv',index=False);print(t)
if __name__=='__main__':axis_check()
