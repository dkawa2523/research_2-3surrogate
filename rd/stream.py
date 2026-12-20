from storage import via_flux
from audit import joint,rhs,sp,cg
from score import targets,check
from design import *
from scipy.linalg import lstsq
from time import perf_counter_ns
def full_ls(u):
    # u contains the actual weighted modal amplitudes, no division by weak source modes
    x=np.zeros((n,nr,3*n-1));i=np.arange(n-1);j=np.arange(n)
    x[i,:,i]=u[:-1]-u[1:]
    x[i+1,:,i]=u[1:]-u[:-1]
    x[j,:,n-1+j]=u;x[j,:,2*n-1+j]=u*L
    X=x.reshape(n*nr,-1)
    s=norm(X,axis=0)
    z=lstsq(X/s,rhs(q,0),lapack_driver='gelsy')[0]/s
    return tuple(np.split(z,[n-1,2*n-1]))
def stream(key):
    seed,d=key
    j=np.arange(1,nr);r=(np.arange(nr)+.5)/nr
    off=-nr*j/np.sqrt(r[1:]*r[:-1])
    T=sp.diags([off,nr*(np.r_[j,0]+np.r_[0,j])/r,off],[-1,0,1])
    f=rhs(s*(.05+(r>.65)),0)
    m=props(seed,d);M=joint(m,T);exact=(solve(m)*q)@V.T
    arr=targets()
    x=np.concatenate([l for name,l,f2 in arr])
    ref={b:solve(m,x,b) for b in [0,16,31]}
    results=[]
    def pack(z):
        a=np.asarray(z,dtype='<f2').tobytes()
        assert len(a)==192
        return np.frombuffer(a,'<f2').astype(float).reshape(z.shape)
    for tol in [0,1.e-4,1.e-6,1.e-8]:
        if tol:
            sol,info=cg(M,f,rtol=tol,atol=0.);assert info==0
            y=sol.reshape(n,-1)
        else:y=exact
        delta=norm(y-exact)/norm(exact)
        # Current through native interfaces from the same 2D run, before rounding.
        flux=(m[0][:,None]*(y[:-1]-y[1:]))@V[:,0]/q[0]
        for method in ['third_late','flux_late','third_early','flux_early','all_ls','material']:
            t0=perf_counter_ns()
            z=y@V[:,:3]/q[:3]
            with np.errstate(all='ignore'):
                if method=='third_late':raw=pack(z)
                if method=='flux_late':raw=pack(np.column_stack((z[:,:2],np.r_[flux,0.])))
                if method=='third_early':aa=triplet(z)
                if method=='flux_early':aa=via_flux(z[:,:2],flux)
                if method=='all_ls':aa=full_ls(y@V)
                if method=='material':aa=m
                if not method.endswith('late'):raw=pack(np.r_[np.concatenate(aa),0.])
                t1=perf_counter_ns()
                if method=='third_late':a=triplet(raw)
                elif method=='flux_late':a=via_flux(raw[:,:2],raw[:-1,2])
                else:a=tuple(np.split(raw[:-1],[n-1,2*n-1]))
            cr=np.concatenate(a)
            t2=perf_counter_ns()
            ok=(np.isfinite(cr)&(cr>0)).all()
            lo,hi=ranges(d)
            valid=((cr>=lo)&(cr<=hi)).all()
            for b in ref:
                if ok:pred=solve(a,x,b)
                offset=0
                for name,l,f2 in arr:
                    sl=slice(offset,offset+len(l));offset+=len(l)
                    err=norm((pred-ref[b])[:,sl]*f2)/norm(ref[b][:,sl]*f2) if ok else np.inf
                    results.append([seed,d,tol,delta,method,int(ok),int(valid),b,name,err,(t1-t0)*1.e-3,(t2-t1)*1.e-3])
    return results
if __name__=='__main__':
    check();rows=[]
    Path('data/stream_sha.txt').write_text('\n'.join(hashlib.sha256(Path(k).read_bytes()).hexdigest()+' '+k for k in ['prospective.txt','stream.py']))
    with Pool(3) as p:
        for out in p.imap(stream,[(i,d) for i in range(930,954) for d in [1,4,8]]):rows+=out
    a=pd.DataFrame(rows,columns='seed d tol actual method positive inside b target err encode_us decode_us'.split())
    a['hit']=a.err<.01
    a.to_csv('data/stream.csv.gz',index=False,compression='gzip')
    b=a.query('b==31 and target=="mask"')
    print(b.groupby(['tol','method']).agg(ok=('positive','sum'),box=('inside','sum'),hits=('hit','sum'),med=('err','median'),p90=('err',lambda x:x.quantile(.9,interpolation="higher")),enc=('encode_us','median'),dec=('decode_us','median')).to_string())
    print(a.groupby(['tol','method']).hit.sum().unstack())
