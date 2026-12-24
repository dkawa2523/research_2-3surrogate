from operator_test import *
def check():
    start();fn=phys();Q,R=np.linalg.qr(umat(single))
    mesh=m.getop(G).mesh;z=mesh.particle(np.ones(mesh.shape),ph.nominal(3.).D)
    n=z/(z*mesh.v).sum()*mesh.vol;one=np.ones_like(n)
    x=np.broadcast_to(np.log(np.stack([n,one*2.2**2,one,one])),(len(single),4)+mesh.shape).copy()
    x[:,0]+=2*np.log(single[:,0,None,None,None]/16.)
    y=model(single,np.load(d/'old.npz')['co'])[2]
    init=[Q@(Q.T@cut(x.reshape(40,-1))),Q@(Q.T@cut(np.broadcast_to(y[...,None],x.shape).reshape(40,-1)))]
    def dc(h):return h.reshape(-1,4,12,18,13)[:,:,:,:,0]/np.sqrt(32.)
    cols=[]
    for p in phases:
        tar=dc(umat(single)@np.load(f'../inputs/wold{p}.npz')['w'])
        for mode,Z in zip(['cold','warm'],init):
            xi=dc(Z)
            for i,name in enumerate(['ln n','2 ln T','ln h','ln r']):
                diff=abs(tar[:,i]-xi[:,i])
                cols.append([p,mode,name,diff.max(),np.mean(diff>1.2*14/np.sqrt(32)),np.ceil(diff.max()*np.sqrt(32)/1.2),np.ceil(diff.max()/1.2)])
    a=pd.DataFrame(cols,columns='phi init field maxdiff frac14 lower_coeff lower_state'.split())
    a.to_csv('../scores/lower.csv',index=False);print(a[a.phi==0].to_string(index=False))
if __name__=='__main__':check()
