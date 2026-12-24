"""Reconstruct physical fields from one spatial phase. q is [I,H,P,a,D,S]."""
from phase import *
def modes(x,m=4):
    return np.fft.ifft(x,axis=-1)[...,:m+1]*np.exp(1j*np.pi*np.arange(m+1)/32)
def lift(c,phi):
    # c = [C0,...,C4] at phi=45, prior to rotating the measurement axes.
    w=np.deg2rad(phi);r=c.copy()
    for m,t,s in [(1,1,-1),(2,0,2),(3,1,-1),(4,0,2)]:
        z=c[...,m]*np.exp(-1j*t*np.pi/4)
        r[...,m]=z.real*np.exp(1j*t*w)+np.sign(s-t)*z.imag*np.exp(1j*s*w)
    return r
def recover(c):
    th=(np.arange(32)+.5)*np.pi/16
    return c[...,:1].real+2*(c[...,1:]@np.exp(-1j*np.outer(np.arange(1,5),th))).real
def forecast(q,p):
    out=predict(q,45,'K4','self',fields=True)
    return {k:recover(lift(modes(out[k]),p))for k in ['ne_m3','Te_eV','h_m3','r_m3']}
def norm(e):
    return np.sqrt(np.sum(e**2*np.arange(1,36,2)[:,None]))
def asym(f):return f-f.mean(axis=-1,keepdims=True)
def profile(x):return np.einsum('bij,i->bj',x[:,:4,:9].mean(axis=1),np.arange(1,18,2))
def run():
    z=np.load(here/'volume.npz')
    p=z['pts'];x=z['X'].copy();x[:,1]/=2;x=np.exp(x);x[:,[0,2,3]]*=1e17
    q=p[p[:,6]==45,:6]
    warm=predict(q,45,plan='K4',aux='self',fields=True)
    names=['ne_m3','Te_eV','h_m3','r_m3'];rows=[];s=[]
    for ph in (21,63):
        assert np.allclose(p[p[:,6]==ph,:6],q)
        model=forecast(q,ph)
        for i,k in enumerate(names):
            truth=x[p[:,6]==ph,i];ref=x[p[:,6]==45,i]
            for key,v in [('solved',recover(lift(modes(ref),ph))),('reuse',warm[k]),('single',model[k]),('truncate',recover(modes(truth)))]:
                assert np.all(v>0)
                e=v-truth
                rows.append([ph,k,key,norm(e)/norm(truth),norm(asym(e))/norm(asym(truth)),norm(asym(truth))/norm(truth),v.min()])
                for j in range(len(q)):
                    s.append([ph,k,key,q[j,0],q[j,-1],norm(e[j])/norm(truth[j]),norm(asym(e[j]))/norm(asym(truth[j]))])
    a=pd.DataFrame(rows,columns='phi field mode total asymmetric fraction minimum'.split())
    a.to_csv(here/'fieldscore.csv',index=False);print(a.round(6).to_string(index=False))
    pd.DataFrame(s,columns='phi field mode I S total asymmetric'.split()).to_csv(here/'fieldsingle.csv',index=False)
def previous():
    r=[]
    for ds in 'AB':
        q=np.loadtxt(here.parent/'data'/(ds+'.csv'),delimiter=',',skiprows=1)
        out=predict(q,45,'K4','self',fields=True)
        f=profile(out['ne_m3']);c=modes(f)/f.mean(-1,keepdims=True)
        for p in (0,45,90):
            ref=np.vstack([np.load(here.parent/f'raw/{"v" if ds=="A" else "r"}{p}_{j}.npz')['prof'][:9]for j in range(len(q)//9)])
            y=modes(ref)/ref.mean(-1,keepdims=True);v=lift(c,p)
            assert abs(v[:,1]*np.exp(-1j*np.deg2rad(p))-transform(out['C'],p)).max()<1e-12
            for m in range(1,5):
                r.append((ds,p,m,np.sum(abs(v[:,m]-y[:,m])**2),np.sum(abs(y[:,m])**2)))
    z=pd.DataFrame(r,columns='ds phi m residual reference'.split()).groupby(['ds','m']).sum(numeric_only=True)
    z['error']=np.sqrt(z.residual/z.reference);print(z.error)
    z[['error']].to_csv(here/'old_modes.csv')
if __name__=='__main__':previous();run()
