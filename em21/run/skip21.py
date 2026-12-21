"""Test a sufficient certificate for omitting the coupled solve. No axial
material information needed in the certificate for a horizontal drive.
Local map on the forecast medium, NOT an error bar on the material estimate."""
from study21 import *
from make import physical
from eval21 import exact
def medium(w,t):
    v=w.copy();v[1:3]=w[0]+t*(w[1:3]-w[0]);return v
def certify(inp,w,t):
    J,b,L=inp;p=w[0]
    y=plane(J,layer(b,p))
    sh=medium(w,t)[:3].ravel()[L[:2]]
    pred=power(y,sh)
    R=norm((sh-p)*y/np.sqrt(sh))
    bnd=np.sqrt(2*pred.max())*R+.25*R**2
    return pred,bnd/(norm(pred)-bnd) if norm(pred)>bnd else np.inf
def run1(i):
    inp=layouts(i);J,b,L=inp
    F=spatial.current(N,J,b);c=group(i)
    w=recover21(book['tm3'][c]);truth=physical(c+200)
    rows=[]
    levels=[1.]
    if i%8==0:levels.extend([1/8,1/32,1/128,1/512,1/2048])
    for t in levels:
        h,u=certify(inp,w,t)
        ref,r=exact(F,medium(w,t),L)
        y,s=exact(F,medium(truth,t),L)
        est=norm(h-ref)/norm(ref)
        assert est<=u+1e-7
        rows.append(dict(i=i,eta=t,bound=u,alg=est,allerr=norm(h-y)/norm(y),ident=norm(ref-y)/norm(y)))
    return rows
if __name__=='__main__':
    book=dict(np.load('inputs21.npz'))
    with Pool(5) as pp:out=pd.DataFrame(sum(pp.map(run1,ids),[]))
    out.to_csv('skip21.csv',index=False)
    out['ok']=out.bound<.01;out['safe']=out.alg<.01
    out['failed']=out.ok&(out.allerr>.01)
    print(out.groupby('eta').agg({'ok':'sum','safe':'sum','failed':'sum','alg':'mean','allerr':'mean','bound':'median','i':'count'}))
