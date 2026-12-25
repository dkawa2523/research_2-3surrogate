"""Additional physical test with a non-commuting boundary. Prediction uses projected
positive kernels with no line parameters. Same correction count and same anchors."""
from forecast44 import *
from scipy.optimize import nnls,minimize_scalar
from scipy.fft import rfft,irfft
from types import FunctionType
from response38 import Balance
from transport.flight import box
def fitflight(X,method,w=5,g='ax'):
    m=op(g).mesh;Z=np.array([data(x,m) for x in X])
    lm,V,U=box(m,w);V=V[0];lm=lm[0]
    l,v,u=m.diag(walllimit);v=v[0]
    knots=np.geomspace(lm.min()*.1,lm.max()*10,24)
    K=lm[None]/(lm[None]+knots[:,None,None])
    def phys(z):return u@z.reshape(m.nz,m.nr)@v.T
    def dictf(z):
        p=U.T@phys(z)@V
        return (U@(K*p)@V.T).reshape(len(K),-1).T
    A=[];C=[];B=[]
    for y,c,d in Z:
        h=norm(y)/1.e5
        A.append(dictf(c)/h);C.append(dictf(d)/h);B.append(phys(y).ravel()/h/1.e5)
    A=np.concatenate(A);C=np.concatenate(C);B=np.concatenate(B)
    def coeff(b):return nnls(A+b*C,B,maxiter=500)
    if method=='recip':
        (y,c,d),(Y,c2,d2)=Z
        b=(c@Y-y@c2)/(y@d2-d@Y)
        if not .3<=b<=.7:raise ValueError(('inadmissible reciprocal beta',b))
    else:
        search=minimize_scalar(lambda b:coeff(b)[1],bounds=(.30,.70),method='bounded',options={'xatol':1.e-8})
        b=search.x
    u0,e=coeff(b)
    def law(s):
        a=np.zeros_like(s)
        for k,vv in zip(knots,u0):
            if vv:a+=vv*s/(s+k)
        return 1.e5*a
    return b,law,e/norm(B)
def dense(L,V,U):
    # compress extended cylinder spectral multiplier to source/target support
    m,z,r=L.shape;nr=V.shape[1];nz=U.shape[0]
    v=(V[:,:,None,:]*V[:,None,:,:]).reshape(m,nr*nr,r)
    u=(U[:,None,:]*U[None,:,:]).reshape(nz*nz,z)
    out=u@L@v.transpose(0,2,1)
    return np.ascontiguousarray(out.reshape(m,nz,nz,nr,nr).transpose(0,1,3,2,4).reshape(m,nz*nr,nz*nr))
class Reduced:
    def __init__(self,m,law,beta,w=5):
        self.m=m;self.beta=beta
        L,V,U=box(m,w)
        self.A=dense(law(L),V,U)
        L,V,U=m.diag(walllimit)
        K=dense(L*centre[3],V,U)
        self.dw=(surface(m,centre)-centre[3]*(m.wallr/(.5*m.dr+walllimit/bvel)+m.wallz/(.5*m.dz+walllimit/bvel)))/m.v
        self.M=self.A+K
        self.eig,self.R=np.linalg.eigh(self.M)
        self.RT=self.R.transpose(0,2,1).copy()
    def mat(self,A,x):
        # split real & imaginary before multiplying real matrices
        h=x.transpose(2,0,1).reshape(len(A),-1)
        out=A@np.stack((h.real,h.imag),axis=-1)
        return (out[:,:,0]+1j*out[:,:,1]).reshape(len(A),self.m.nz,self.m.nr).transpose(1,2,0)
    def loss(self,x):
        m=self.m;n,T,u=x.reshape(3,*m.shape)
        S,a,b,l=factors(n,T,u,centre)
        y=(self.beta*S+a*u)*m.sv
        diag=l+a+b+self.dw
        shift=.5*(diag.max()+diag.min())
        V=shift-diag
        inv=1./(self.eig+shift).reshape(len(self.M),m.nz,m.nr).transpose(1,2,0)
        def solve(p):
            h=rfft(p,axis=2)
            return irfft(self.mat(self.R,inv*self.mat(self.RT,h)),n=m.nt,axis=2)
        z=solve(y)
        for _ in range(4):z=solve(y+V*z)
        return (irfft(self.mat(self.A,rfft(z,axis=2)),n=m.nt,axis=2)*m.sv).ravel()
def customprep(rec,name):
    if name not in ['free','recip','double']:return prep(rec,name)
    beta,law,err=fitflight(rec[:1] if name=='free' else rec[:2],name)
    m=op('ax').mesh;L=m.diag(walllimit)[0]
    t=list(centre);t[0]=beta;t[2]=law(L)[0,0,0]*.001
    tools=[];fn=None
    for i in (4.6,13.,7.5):
        tool=Audit(scale_rec(rec[0],i/7.5),t,12)
        if fn is None:fn=Reduced(tool.op.m,law,beta)
        def residual(x,a,q,base=tool.t):
            r=Balance.fun(base,x,a,0.);r[2]+=fn.loss(x);return r
        tool.t.fun=residual
        tools.append(tool)
    return tools,t,err
def runfly(job):
    # Common function, add second shot cost to the two methods using it.
    import inspect
    ns={}
    src=inspect.getsource(run).replace("['pair','local2']","['pair','local2','recip','double']")
    exec(src,dict(globals(),prep=customprep),ns)
    ns['run'](job)
if __name__=='__main__':
    if 'test' in sys.argv:
        for a in range(2):
            raw=np.load(f'transport/flight_ax{a}.npz');R=raw['X']
            np.savez(f'lab/fly{a}.npz',X=R,cpu=raw['cpu'])
            for name in ['free','recip','double']:
                st=process_time()
                t,law,err=customprep(R,name)
                print(a,name,law,err,process_time()-st,flush=True)
                b=solvepair(t,law,0,6.);print(b[1],flush=True)
    else:
        with Pool(4,maxtasksperchild=1) as pl:pl.map(runfly,[(a,n,'fly',8) for a in range(2) for n in sys.argv[1:]],chunksize=1)
