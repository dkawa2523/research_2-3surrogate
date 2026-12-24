"""After K4 volume experiment, check m=5 and m=6."""
from volume import *
def six(c,p):
    r=c.copy()
    r[...,:5]=lift(c[...,:5],p)
    r[...,5]=c[...,5].real*np.sqrt(.5)*np.exp(1j*np.deg2rad(p))+c[...,5].imag*np.sqrt(.5)*np.exp(1j*np.deg2rad(p))
    r[...,6]=c[...,6].real+c[...,6].imag*np.exp(2j*np.deg2rad(p))
    th=(np.arange(32)+.5)*np.pi/16
    return r[...,:1].real+2*(r[...,1:]@np.exp(-1j*np.outer(np.arange(1,7),th))).real
def forecast6(q,p):
    out=predict(q,45,'K6','self',limit='coeff',fields=True)
    return {k:six(modes(out[k],6),p) for k in ['ne_m3','Te_eV','h_m3','r_m3']}
def trial6():
    z=np.load(here/'volume.npz');p=z['pts'];x=z['X'].copy();x[:,1]/=2;x=np.exp(x);x[:,[0,2,3]]*=1e17
    q=p[p[:,6]==45,:6];names=['ne_m3','Te_eV','h_m3','r_m3'];rows=[]
    for ph in (21,63):
        model=forecast6(q,ph)
        for i,k in enumerate(names):
            truth=x[p[:,6]==ph,i];ref=x[p[:,6]==45,i]
            for key,v in [('solved',six(modes(ref,6),ph)),('single',model[k]),('truncate4',recover(modes(truth,6)[...,:5]))]:
                assert np.all(v>0)
                e=v-truth
                rows.append([ph,k,key,norm(e)/norm(truth),norm(asym(e))/norm(asym(truth)),norm(asym(truth))/norm(truth),v.min()])
    a=pd.DataFrame(rows,columns='phi field mode total asymmetric fraction minimum'.split())
    a.to_csv(here/'six.csv',index=False);print(a.round(6).to_string(index=False))
if __name__=='__main__':trial6()
