"""Post hoc matched fits and robustness summaries, no parameter adjustment."""
from integrated14 import *
from budget14 import interval
def final_stats():
    raw=pd.read_csv('data/spectral.csv')
    def g(method,plane):
        return raw[(raw.method==method)&(raw.projected==plane)].sort_values(['seed','b','type']).spectral.values.reshape(16,-1)
    rows=[]
    for method in labels:
        a=g(method,'continuous')
        for base,mapname in [('v13','continuous'),('old7','continuous'),('native1','continuous'),('native7','continuous'),(method,'coarse')]:
            z=g(base,mapname)
            rows.append([method,base,mapname,100*np.median(a),100*np.median(z),*interval(a,z),np.mean(a<z),100*np.quantile(a,.9),100*np.max(a)])
    x=pd.DataFrame(rows,columns='method base plane error baseline gain lo hi wins p90 worst'.split())
    x.to_csv('data/spectral_gains.csv',index=False)
    print(x.query('method=="unpooled" or method=="native1" and base=="native7"').round(6).to_string(index=False))
    print('per family and heater')
    print(100*raw.query('projected=="continuous"').groupby(['family','type','method']).spectral.median().unstack())
    print('cutoff8 and 2', raw[['change8','change2']].quantile([.5,.9,1]).values*100)
def compare():
    # Same predictions for unpooled vs full precision; test block constraint in same local loss.
    bdata=Path('data/new.bin').read_bytes()
    _,fs,S=newpreset()
    S=S['continuous']
    out=[]
    for i,key in enumerate(newkeys()):
        mat=mat14(*key)
        Y=solve2(mat,48,'fe')
        g=estimate(Y)
        V,qq,L=basis(48,1)
        u=(Y@V)[:,1]/qq[1]
        Z=np.zeros((48,47))
        np.fill_diagonal(Z,(2*u[:-1]+u[1:])/6)
        np.fill_diagonal(Z[1:],(u[:-1]+2*u[1:])/6)
        a16=nnls(Z@edge,Z@g[1])[0]
        loc=pack(g[0],a16)
        rec=bdata[256*(5*i+4):256*(5*i+5)]
        assert rec==whole(Y)
        bs=[6,22,38]
        bench=direct_integrated(mat,bs)[caps[-1]]
        def evaluate_model(m,a,b):
            return compile_op(fe(m,a,q64,b,scheme='fe'))
        for j,b in enumerate(bs):
            for k,op in [('global16',dec14(code(Y,'native1'),b,'native1')),
                         ('local16',dec14(loc,b,'native1')),('raw47',evaluate_model(*g,b)),
                         ('pack47',dec14(rec,b,'unpooled')),('knownFE',evaluate_model(*mat,b)),
                         ('knownExact',compile_op(fe(*mat,q64,b,scheme='exact')))]:
                U,w=op;z=U@(w@S)
                for h,f in enumerate(fs):
                    out.append([key[1],key[2],b,h,k,norm((z-bench[j])*f)/norm(bench[j]*f)])
    x=pd.DataFrame(out,columns='family seed b type method error'.split())
    x.to_csv('data/ablations.csv',index=False)
    print('matched fits',x.groupby('method').error.median()*100)
if __name__=='__main__':final_stats();compare()
