"""Compute the phase interpolation errors at one fixed physical state and several drive strengths."""
from truth import *
import mxplan
from angle import predict as midpoint
eps=[.035,.05,.065,.08,.10,.12,.14]
angles=[0,30,45,90]
# first layout with stronger splitting, low pressure, top enhanced
point=testpts.reshape(10,2,9,6)[5,1,4]
def check(arg):
    ep,phi=arg
    tic=clock();mxplan.e=ep;mxplan.ext.cache_clear()
    v,z,y=solve(point,phi)
    np.savez(raw/f'a{ep}_{phi}.npz',pt=point,J=v,z=z,cpu=clock()-tic,prof=y)
    return ep,phi,v
def interp(u,v,phi):
    r=np.exp(-2j*np.deg2rad(phi));return .5*((1+r)*u.real+(1-r)*v.real)
def report():
    sr=[]
    for ep in eps:
        a={p:np.load(raw/f'a{ep}_{p}.npz')['J'] for p in angles}
        for p in [30,45]:
            v=interp(a[0],a[90],p)
            y=a[p];sr.append([ep,p,y.real,y.imag,v.real,v.imag,y.real-v.real,y.imag-v.imag])
    r=pd.DataFrame(sr,columns='eps phi jre jim interpR interpI errR errI'.split())
    r.to_csv('../scores/angle_eps.csv',index=False);print(r.to_string(index=False))
    for c in ['errR','errI']:
        for phi in (30,45):
            a=r[(r.phi==phi)&(r.eps>=.05)&(r.eps<=.10)]
            print(c,phi,np.polyfit(np.log(a.eps),np.log(abs(a[c])),1))
if __name__=='__main__':
    if len(sys.argv)>1:
        start();batch(check,list(product(eps,angles)),int(sys.argv[1]))
    report()
