"""Verify the deposited result tables. With 'smoke' also generate selected forecasts and solve on the two grids."""
from model import *
import sys
check('pre.sha');check('pre2.sha')
x=pd.read_csv('results.csv')
u=pd.read_csv('unregistered.csv').pivot(index='i',columns='k',values='risk')
d=pd.read_csv('breakdown.csv')
v=pd.read_csv('pairs.csv')
assert (len(x),len(u),len(d),len(v))==(8160,64,64,96)
assert np.max(abs(d.fast.values-u.even.values**2))<1e-12
assert np.max(abs(d['floor']+d.structure+d.inversion+d.numerical+d.cross-d.fast))<1e-12
assert np.max(abs(v.all2-v.id2-v.num2-v.cross))<1e-12
assert np.max(v.residual)<1.1e-9
assert (u.even<u.forward).all() and (u.even<u.mean6).all()
for key,val in [('even',5.819242),('mean6',9.600512),('optimum',5.517840)]:
    assert abs(u[key].mean()*100-val)<1e-5
z=x.query('n==10 and pre==1 and k=="B" and m==3')
assert abs(100*z[z.obs=='both'].P.mean()-.90204)<1e-4
assert abs(100*z[z.obs=='avg'].P.mean()-10.94883)<1e-4
h=pd.read_csv('isolate.csv').groupby('mode').P.mean()*100
assert abs(h.both-1.525304)<1e-5
print('Stored metrics and SHA-256 manifests verified.')
if 'smoke' in sys.argv:
    from design import *
    import unknown
    from solve import checks
    from make import physical
    unknown.A2=dict(np.load('fresh.npz'))
    assert len(forecast(400))==83 and len(unknown.freeze_one(600))==8
    for i in (400,435,473):
        J,b,L=inputs(i);p=data(A,context(i));H=layer(b,p[0])
        F=spatial.current(N,J,b);Y=np.zeros_like(F);Y[:2]=plane(J,H)
        bg=np.empty_like(F.real);bg[:]=p[0];bg[2]=p[3]
        assert checks(N,J,b,Y,bg)['res']<1e-11
        S=inflate(L,physical(context(i)))
        E,_=spatial.solve_sigma(F,S,tol=1e-9)
        assert checks(N,J,b,E,S)['res']<1.1e-9
        P=power(E,S)
        pred=predict((J,b,L),A,context(i),fast)
        err=norm(pred-P)/norm(P)
        assert abs(z[(z.obs=='both')&(z.i==i)].P.item()-err)<1e-6
    print('Two acquisitions, 3D background, fine-grid residuals, final power errors verified.')
