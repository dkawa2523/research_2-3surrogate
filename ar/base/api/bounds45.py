from drive45 import *
from transport.flight import operator
def allowed(l,x,Qmax=np.inf):
    m=op('ax').mesh;Y,c,d=reciprocal.parts(x,m).reshape(3,*m.shape)/m.sv
    K=operator(m,l,3);s=Y-K.net(c);t=-K.net(d)
    # necessary and sufficient for r>0,u>r,q>=0, plus an optional maximum.
    a=[c,x[3]-c,s];b=[d,-d,t]
    if np.isfinite(Qmax):
        a.append(Qmax*c-s);b.append(Qmax*d-t)
    a,b=map(np.array,(a,b));x=-a/b
    return max(.3,x[b>0].max()),min(.7,x[b<0].min())
if __name__=='__main__':
 for l in [0,1]:
    for i in range(2):
        r=np.load(f'ax/{l}{i}.npz')
        lib,b,z=record(l,i)
        for name,x in zip(['7.5','13','.72','4','.035'],[*z['X'],*r['R']]):
            print(l,b,name,np.round([allowed(l,x),allowed(l,x,3.e5)],7).ravel())
