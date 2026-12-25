"""Reduce the measured balances to five effective coefficients."""
from design import *
from scipy.optimize import brentq
def poly(T):
    u=np.log(T)
    return 2.336e-14*T**1.609*np.exp(.0618*u*u-.1171*u**3)
def global_model(p):
    # analytic no-data competitor: local steady excited production balanced
    # by step ionization and superelastic decay, without diffusion or pooling.
    g=nominal(p)
    def rate(T):
        a,b=g.rates(T);s=2.05*np.exp(-4.95/T)
        return a+b*s/(s+2.)
    T=brentq(lambda T:rate(T)-g.D*(T+C.k*Tg/e)/(T0+C.k*Tg/e)*((2.40482556/R)**2+(pi/H)**2),1.,6.)
    return Gas(p,g.D*(T+C.k*Tg/e)/(T0+C.k*Tg/e),2.5*e*T/(me*g.Ng*poly(T)),g.Ng*poly(T)/g.collision(T),rate(T)/g.rates(T)[0],0.)
def fit(p,row):
    n,T,P,J,wallflux=row.astype(float)
    m=Mesh(n.shape[1],n.shape[0],1)
    g=nominal(p);V=m.v
    # flux includes the area per boundary control volume, stored with density units 1e17
    D=brentq(lambda a:np.sum(m.wall(a)*n)-wallflux.sum(),.1,200.)
    cm=(V*P).sum()/np.sum(.5*V*me*g.collision(T)*J**2/(scale*n*e**2))
    iz,ex=g.rates(T)
    ci=wallflux.sum()/np.sum(V*n*iz)
    elastic=3*me/M*(T-C.k*Tg/e)*g.collision(T)*cm
    cx=((P*V).sum()/(scale*e)-np.sum(escape*T*wallflux)-np.sum(V*n*(15.76*ci*iz+elastic)))/(12.14*np.sum(V*n*ex))
    conv,cond=m.terms(n,T,replace(g,D=D))
    # Integrated weak heat balance. Subtract the uniform component via the test function.
    r=P*V/(scale*e)-escape*T*wallflux-conv-V*n*(15.76*ci*iz+12.14*cx*ex+elastic)
    chi=np.sum((T-T.mean())*r)/np.sum((T-T.mean())*cond)
    return Gas(p,D,chi,cm,ci,cx)
def params(i,name):
    p=pressures[i];g=nominal(p)
    if name=='direct':return replace(g,cx=11.55/12.14)
    z=global_model(p)
    if name=='global':return z
    a=fit(p,np.load('axis.npy')[i])
    if name=='reaction':return replace(z,ci=a.ci,cx=a.cx)
    if name=='transport':return replace(a,ci=z.ci,cx=z.cx)
    if name=='rf':return replace(z,cm=a.cm)
    if name=='hybrid':return a
    raise KeyError(name)
if __name__=='__main__':
    rows=[]
    for i in range(2):
        for name in ['direct','global','hybrid']:
            g=params(i,name);print(name,g)
            rows.append(dict(model=name,**vars(g)))
    pd.DataFrame(rows).to_csv('calibration.csv',index=False)
