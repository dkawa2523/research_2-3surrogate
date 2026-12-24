from core import *
import json
phases=(0,45,90)
# Order of layout tuple H,D,half-separation. No split used for single control
sets=[(h,P,a,D,S) for h,D,S in [(27.6,45.35,2.15),(34.4,47.65,3.60)] for P,a in product([2.64,3.36],[.245,.395])]
sets += [(30.2,3.12,.28,48.85,3.85),(32.6,2.88,.36,46.25,3.1)]
def test(Is):
    return np.array([(i,h,P,a,D,z) for h,P,a,D,S in sets for z in [0.,S] for i in Is])
testpts=test(Iset)
candidates=('current','heat','density','shield','free')
def ZZ(p):
    u=inputs(p);return np.c_[np.ones(len(p)),u[:,[1,4]]]
def L(p):return inputs(p)[:,[0,2,3]]
def choose(p,k,co,w=None):
    u=inputs(p)
    if k=='current':return u[:,0]
    if k=='heat':return state(p,'plain',np.empty(0))[0][:,6]
    if k=='density':return state(p,'splice',co)[0][:,6]
    if k=='shield':return state(p,'shield',co)[0][:,0]
    if k=='free':return L(p)@w
    raise KeyError(k)
def Dmat(p,k,co,w=None):
    z=ZZ(p)
    if k=='wide':z=np.c_[z,L(p)]
    elif k!='geom':z=np.c_[z,choose(p,k,co,w)]
    return z*(p[:,5:6]/4.)**2
def vec(X):
    return polar(np.exp(X[:,:N//4].reshape(-1,12,18,32)))
def J(X,phi):
    v=vec(X);return (spec(v)/v.mean(1))*np.exp(-1j*np.deg2rad(phi))
def dJ(X,H,phi):
    h=1e-3
    return (J(X+h*H,phi).real-J(X-h*H,phi).real)/(2*h)
def rank(y,co):
    # free = fit x,p,a unconstrained on training fold, refit inside every LOO
    def fit(ids):
        z=ZZ(twin);M=np.c_[z,L(twin)]
        w=np.linalg.lstsq(M[ids],y[ids],rcond=None)[0][3:]
        w=w/np.linalg.norm(w)
        def press(v):
            h=v@np.linalg.pinv(v[ids]);return y-h@y[ids]
        ed={k:press(Dmat(twin,k,co,w)) for k in candidates}
        e=press(z);return ed,e,w
    ids=np.arange(len(y));ed,e,w=fit(ids)
    # In each fold the free slope is learned on nine rows, never the left-out row.
    folds=[fit(np.delete(ids,j))for j in ids]
    z=ZZ(twin);res=np.eye(len(z))-z@np.linalg.pinv(z)
    b=np.stack([res@choose(twin,k,co,w) for k in candidates])
    b=b/np.linalg.norm(b,axis=1,keepdims=True)
    loss=np.array([[f[0][k][j] for j,f in enumerate(folds)]for k in candidates])
    den=np.linalg.norm([f[1][j]for j,f in enumerate(folds)])
    sc=np.linalg.norm(loss,axis=1)/den
    out=dict(order=[candidates[j] for j in np.argsort(sc)],scores=dict(zip(candidates,sc)),
         r2={k:1-ed[k]@ed[k]/(e@e) for k in candidates},w=list(w),cos=(b@b.T).tolist(),target=y.tolist(),loo=loss.tolist(),baseline=float(den))
    return out
def run(phi,h=.02):
    starttime=clock();start();co,_=data2d();fn=phys();X=field(twin,co)
    out={};xp=X.copy();xm=X.copy()
    for k in range(1,4):
        xp+=fn(twin,xp,phi,h);xm+=fn(twin,xm,phi,-h)
        y=(J(xp,phi).real-J(xm,phi).real)/(2*h)
        out[k]=rank(y,co);out[k]['cpu']=clock()-starttime
        print(k,out[k]['order'],out[k]['scores'],out[k]['w'],out[k]['cpu'],flush=True)
    name=f'probe{phi}' if h==.02 else f'check{phi}'
    (Bdir/(name+'.json')).write_text(json.dumps(out,indent=1))
if __name__=='__main__':run(int(sys.argv[1]),float(sys.argv[2]) if len(sys.argv)>2 else .02)
