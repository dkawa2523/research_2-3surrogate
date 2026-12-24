"""Exploration after phi=0 evaluation. No label read. Uses training structures only."""
from freeze import *
def local(phi):
    tic=clock();start();fn=phys()
    f=np.load(A/f'single{phi}_1.npz');wu=f['Wu'];df=f['diff']
    co=data2d()[0]
    p=np.repeat(twin,81,axis=0);p[:,0]=np.tile(np.linspace(7.5,15.5,81),10)
    y=J(U(p)@wu[:,:N//4],phi).real.reshape(10,81)
    q=twin.copy();q[:,0]=p[::1,0].reshape(10,81)[np.arange(10),np.argmin(abs(y),axis=1)]
    r=q.copy();r[:,5]=0.
    def b(s):
        h=q.copy();h[:,0]+=s
        return J(U(h)@wu[:,:N//4],phi).real
    slope=(b(.01)-b(-.01))/.02
    x0=U(q)@wu
    z=fn(q,x0,phi)-fn(r,x0,phi)
    t=dJ(x0,z,phi)/slope
    w=loadw(phi,'free');scores={};per={}
    for key in candidates:
        h=Dmat(q,key,co,w)@np.linalg.pinv(Dmat(twin,key,co,w))@df
        e=(dJ(x0,h,phi)/slope-t)*1000
        scores[key]=float(np.mean(abs(e)));per[key]=list(e)
    out=dict(training_I=q[:,0].tolist(),slope=slope.tolist(),score=scores,per=per,cpu=clock()-tic)
    Path(f'../scores/near{phi}.json').write_text(json.dumps(out,indent=1))
    print(phi,scores,flush=True)
if __name__=='__main__':local(int(sys.argv[1]))
