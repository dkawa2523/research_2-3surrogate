import plan22 as p22
from plan22 import *
from make import physical
def one(i):
    c=ctx(i);rec=record(i);inp=inputs22(i);J,b,lab=inp
    pred=[]
    for cfg in opts:
        y=output(inp,rec,cfg)
        assert stamp(y)==sign[i,*cfg]
        pred.append((cfg,y))
    w=sample(physical(c+3000));s=medium(lab,w)
    E,r=ref(Green(g,w[0],w[3]),J,b,s,1e-11)
    P=g.power(E,s);z=P-g.power(E[:2],s[:2]);out=[]
    for obs in ['both','tm','te','zfixed','zhost','avg','native']:
        q=sample(decode(*rec,obs));S=medium(lab,q)
        e,t=ref(Green(g,q[0],q[3]),J,b,S,1e-11)
        r=max(r,t);pred.append((('ref','host',0,obs),g.power(e,S)))
    for k,key in [('E','flat'),('J2','harm'),('J3','harm')]:
        for m in [4,6,7,8,10,14]:pred.append(((k,key,m,'oracle'),run22(inp,w,k,key,m)))
    for cfg,y in pred:
        out.append([i,*cfg,norm(y-P)/norm(P),abs(y.sum()/P.sum()-1),abs(y.max()/P.max()-1),y.min()<0])
    v=Green(g,w[0],w[3]);u=v.incident(J,b);mismatch=norm(E[2])/norm(E)
    return out,[i,c,b,r,z.sum()/P.sum(),norm(z)/norm(P),mismatch,norm(E[:2]-u)/norm(E)]
if __name__=='__main__':
    check('pred22.sha');p22.bank=dict(np.load('records22.npz'));sign=pd.read_csv('pred22.csv').set_index(cols).stamp.to_dict()
    with Pool(6) as pp:rows=pp.map(one,ids,chunksize=1)
    d0=pd.DataFrame(sum([r[0] for r in rows],[]),columns=cols+['err','total','peak','negative'])
    d0.to_csv('err22.csv',index=False)
    h=pd.DataFrame([r[1] for r in rows],columns='i c b res zfrac zNorm Ez redistribution'.split())
    print('res',h.res.max());h.to_csv('case22.csv',index=False)
    print(d0.query('k=="ref" or (k=="J2" and m==8 and base=="harm")').groupby(['k','obs']).err.mean()*100)
