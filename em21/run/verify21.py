from study21 import *
from eval21 import exact
from make import physical
from choices21 import capture_fast,recon,solution
check('pre21.sha')
check('choices21.sha')
x=pd.read_csv('out21.csv');f=pd.read_csv('choice_out21.csv')
assert len(x)==5952 and f.i.nunique()==256
assert len(pd.read_csv('mix21.csv'))==1064
assert (pd.read_csv('route21.csv',index_col='c').sum()==16).all()
assert max(x.res.max(),f.res.max())<1.1e-9
for i,c in [(935,233),(1201,500)]:
    inp=layouts(i);J,b,L=inp
    w=physical(c)
    if i<1200:
        z=np.load('inputs21.npz')['tm3'][group(i)];d=x[x.drive=='h']
    else:
        z=capture_fast(physical(c,N*3),True);d=f[f.noise==0]
    p,_=exact(spatial.current(N,J,b),w,L)
    h=solution(inp,recover21(z),10)
    e=d[(d.i==i)&(d.k=='tm4')&(d.n==10)].err.item()
    assert abs(norm(h-p)/norm(p)-e)<1e-7
    print(i,'error %',e*100)
print('OK')
