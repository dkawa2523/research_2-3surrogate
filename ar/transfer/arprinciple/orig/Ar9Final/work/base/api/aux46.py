"""Complementary, fixed before reading any new reference output d. No reference used."""
from model46 import *
def baseline():
    old=pd.read_csv('prior/turn/mix.csv')
    return (old.X-old.F).median()
def rootone(I,d,L):
    sw=L[2]/L[0]>(10/7)**3
    return rootpoly(I,d*L/I**2 if sw else d,sw)
def extract(v):
    V=v['V'];return contrast(V)[...,J],V[:,:,J,-1].mean(1),v['R']
def adjusted(med,grid):
    target=np.load(f'forecast/near{med}F12.npz')
    u0,l0,r0=extract(target)
    z=np.load(f'forecast/near{med}Z12.npz')
    uZ,lz,rz=extract(z)
    u1,l1,r1=extract(np.load('forecast/proxy0F12.npz'))
    u2,l2,r2=extract(np.load(f'forecast/proxy0{grid}12.npz'))
    d=u2-u1
    y=u0+d
    r=np.array([[rootone(curr[J],v,ll) for v in line] for ll,line in zip(l0,y)])
    # First variation at target root via derivative of interpolation numerator in untransformed contrast units
    A=np.zeros_like(r)
    h=np.zeros_like(r)
    delta=np.zeros_like(r)
    for j,s in np.ndindex(r.shape):
        I=curr[J];sw=l0[j,2]/l0[j,0]>(10/7)**3
        w=l0[j]/I**2 if sw else np.ones(4)
        x=np.log(I) if sw else 1/I
        u=np.log(r0[j,s]) if sw else 1/r0[j,s]
        dx=1/r0[j,s] if sw else -1/r0[j,s]**2
        der=np.polyval(np.polyder(np.polyfit(x,u0[j,s]*w,3)),u)*dx
        ww=np.polyval(np.polyfit(x,w,3),u)
        dd=np.polyval(np.polyfit(x,d[j,s]*w,3),u)
        h[j,s]=der/ww;delta[j,s]=dd/ww;A[j,s]=-dd/der
    return dict(f=r0,z=rz,simple=r0+baseline(),proxyf=r1,proxyx=r2,shift=r2-r1,plus=r0+(r2-r1),field=r,linear=r0+A,slope=h,defect=delta,labf=label(u0),labz=label(uZ),labfield=label(y))
if __name__=='__main__':
    rows=[]
    for g,k in product(['X','Ynew'],range(4)):
        a=adjusted(k,g)
        for j,s in np.ndindex((8,8)):
            rows.append(dict(k=k,j=j,s=s,g=g[0],**{t:v[j,s] for t,v in a.items()}))
    d=pd.DataFrame(rows);d.to_csv('forecast/prior.csv',index=False)
    print('legacy median',baseline())
    print(d.query("j==4 and s==2").round(4).to_string(index=False))
