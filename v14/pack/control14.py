"""Matched comparisons, post hoc. Compare all methods under the same output geometry."""
from fit14 import *
from budget14 import interval
def make(key):
    data=[]
    for t in ['FE1','hidden']:
        y=source(key,t);bb=[code(y,k) for k in ['old7','v13','native1','native7']]
        data.append((t,bb,tempfit(y)))
    return key,data
def compare(args):
    key,data=args
    W=weights(cfg,None)
    fs=[dctn(f,norm='ortho').ravel() for f in source_fields()]
    out=[]
    for t,bufs,rf in data:
        s=1+int(t=='hidden');mat=model(key,t=='hidden')
        G=direct_integrated(mat,[b*s for b in bl])
        for k,blob in zip(['old7','v13','native1','native7','analytic16','analytic16x7','FE47','analytic47'],bufs+bufs[2:]+[rf,rf]):
            for j,b in enumerate(bl):
                if k=='analytic47':op=analytic(blob,b)
                elif k in ['analytic16','analytic16x7']:
                    v=read(blob);op=compile_op(fe(v[:48],edge@v[48:],q64,b,scheme='exact'))
                else:op=dec14(blob,b,'unpooled' if k=='FE47' else k)
                U,w=op;p=U@(w@W)
                z=G[caps[-1]][j,::s]
                for i,f in enumerate(fs):
                    pr=idctn((p*f).reshape(48,*cfg[:2]),axes=(-2,-1),norm='ortho')
                    y=idctn((z*f).reshape(48,*cfg[:2]),axes=(-2,-1),norm='ortho')
                    out.append([key[1],key[2],t,k,b,i,norm((p-z)*f)/norm(z*f),abs(pr.max()/y.max()-1),abs(pr-y).max()/y.max(),norm((G[caps[-2]][j,::s]-z)*f)/norm(z*f)])
    return out
def main():
    integrated14.size2=cfg
    integrals.cache_clear();integrals()
    jobs=[make(key) for key in keysother()]
    out=[]
    with Pool(4) as pool:
        for i,rows in enumerate(pool.imap(compare,jobs)):
            out+=rows
            if i%4==0:print(i,flush=True)
    d=pd.DataFrame(out,columns='family seed task method b type error peak maxerr gap'.split())
    d.to_csv('data/control.csv',index=False)
    print(d.groupby(['task','method']).error.median().unstack().mul(100).round(6).to_string())
    print(d.query('method=="analytic47"').groupby('task')[['peak','maxerr','gap']].median().mul(100))
    s=pd.read_csv('data/robust.csv').query('method=="integralNN"')
    assert np.allclose(d.query('method=="analytic47"').error.values,s.error.values,rtol=1.e-9,atol=1.e-11)
    x=[]
    for t,g in d.groupby('task'):
        arrays={k:h.sort_values(['seed','b','type']).error.values.reshape(20,-1) for k,h in g.groupby('method')}
        a=arrays['analytic47']
        for name,v in arrays.items():x.append([t,name,100*np.median(a),100*np.median(v),*interval(a,v),np.mean(a<v)])
    df=pd.DataFrame(x,columns='task baseline error base gain lo hi win'.split())
    df.to_csv('data/control_stats.csv',index=False)
    print(df.round(5).to_string(index=False))
if __name__=='__main__':main()
