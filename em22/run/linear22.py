"""Correct strict first-order map from layered response; no reference fields.
Contrast eta multiplies *both* conductivity changes. Corrections in two
horizontal polarizations only. This is separate from the strong J2 benchmark."""
from data22 import *
import sys
def first(inp,q,kind='L'):
    J,b,lab=inp
    s=q[3] if kind!='blind' else np.full(d,2.5)
    L=Layer(q[0],s)
    U=L.source(J,b)
    D=medium(lab,q)[:2]-L.B[:2]
    f=g.hf(D*U)
    if kind=='T':
        k=g.x*f[0]+g.y*f[1]
        f[0]-=g.x*k;f[1]-=g.y*k
    V=-L.inv(f)
    P0=g.power(U,L.B[:2])
    P1=g.power(U,D)+(g.power(U+V,L.B[:2])-g.power(U-V,L.B[:2]))*.5
    return np.stack([P0,P1])
def inputs(i):return layout22(6000+i,i//12)
def scale(q,t):
    anchor=q[[0,0,0,3,3,3]]
    return anchor+t*(q-anchor)
def pred():
    y={}
    for i in range(24):
        inp=inputs(i);rec=[bank[k][i//4] for k in ['te','tm']]
        q=sample(decode(*rec))
        for kind in ['L','blind','T']:y[f'{i}_{kind}']=first(inp,q,kind)
    np.savez('linear_plan.npz',**y)
    freeze('linear.sha','linear22.py linear_plan.npz records22.npz data22.py slab22.py local22.py modal22.cpp'.split())
def evaluate(i):
    from make import physical
    inp=inputs(i);J,b,lab=inp
    w=sample(physical(3000+i//4))
    q=sample(decode(*[bank[k][i//4] for k in ['te','tm']]))
    r=[]
    for tag,v in [('true',w),('fitted',q)]:
        GF=Green(g,v[0],v[3])
        for t in [0.,1/128,1/64,1/16,1/4,1]:
            S=medium(lab,scale(v,t))
            E,res=ref(GF,J,b,S,1e-12)
            y=g.power(E,S)
            for kind in ['L','blind','T','zero']:
                p,h=forecast[f'{i}_'+(kind if kind!='zero' else 'L')]
                z=p+t*h if kind!='zero' else p
                r.append((i,t,tag,kind,norm(y-z)/norm(y),norm((y-z).sum((1,2)))/norm(y.sum((1,2))),int(z.min()<0),res))
    return r
if __name__=='__main__':
    bank=dict(np.load('records22.npz'))
    if 'pred' in sys.argv:pred()
    else:
        check('linear.sha')
        forecast=dict(np.load('linear_plan.npz'))
        with Pool(4) as pp:out=pp.map(evaluate,range(24))
        t=pd.DataFrame(sum(out,[]),columns='i eta medium mode err prof neg res'.split())
        t.to_csv('linear22.csv',index=False)
        print(t.groupby(['medium','eta','mode']).err.mean().unstack()*100)
        print(t.groupby(['medium','eta','mode']).prof.mean().unstack()*100)
