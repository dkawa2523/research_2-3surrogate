from quadratic import *
from angle import predict as average
from stats import meanabs,maximum
import trainpair
def run():
    reroute();co=data2d()[0]
    truth=pd.read_csv('../scores/reference.csv')
    out=[];rr=[]
    for k,it in product(('density','current','free','heat','wide'),(10,16)):
        m1={}
        for p in phases:
            x=root/'weights';u=np.load(x/f'single{p}_1.npz')['Wu'];v=np.load(x/f'{k}{p}.npz')['v'+str(it)]
            f=np.load(root/'frozen'/f'{k}{p}.npz');q=np.array(f['pred'][it-1]).reshape(20,9)
            # Legacy rank field was for 11 base columns. Always count actual coefficient rows.
            assert len(u)==21
            m1[p]=(u,v,loadw2(p,k),q,f['logs'][it-1])
        for p in (*phases,-45):
            r=truth[truth.phi==abs(p)].sort_values('curve')
            vals=m1[p][3].real if p!=-45 else average(m1[0][3],m1[90][3]).real
            tic=clock();n,x=np.array([roots(Iset,j)for j in vals]).T
            pts=testpts[::9].copy();pts[:,0]=np.nan_to_num(x,nan=11.5)
            def y(p):
                u,v,w,_,_=m1[p];return trainpair.curve(pts,p,u,v,k,co,w)
            b=y(p).real if p!=-45 else average(y(0),y(90)).real
            est=np.array([refine(Iset,j,x1,x2)for j,x1,x2 in zip(vals,x,b)])
            sec=clock()-tic
            e=(est-r.truth.to_numpy())*1000;de=e[1::2]-e[::2];miss=np.maximum(r.trueN.to_numpy()-n,0);extra=np.maximum(n-r.trueN.to_numpy(),0)
            for j in range(10):
                rr.append([k,it,p,j,est[2*j],est[2*j+1],*e[2*j:2*j+2],de[j],miss[2*j:2*j+2].sum(),extra[2*j:2*j+2].sum()])
            spent=0.;calls=0
            for a in ([p] if p!=-45 else [0,90]):
                ll=m1[a][4];spent+=sum(ll[2:6]);calls+=ll[1]
                if k=='free':spent+=json.loads((Bdir/f'probe{a}.json').read_text())['3']['cpu'];calls+=60
            out.append([k,it,p,len(u)+len(v),int(calls),spent+sec,miss.sum(),extra.sum(),np.isfinite(e).sum(),np.isfinite(de).sum(),meanabs(e),meanabs(de),maximum(e),maximum(de)])
    a=pd.DataFrame(out,columns='method it phi rank calls cpu miss false nr npairs abs shift errmax dmax'.split());a.to_csv('../scores/extra.csv',index=False)
    r=pd.DataFrame(rr,columns='method it phi case hat0 hat1 err0 err1 errshift miss false'.split());r.to_csv('../scores/extra_cases.csv',index=False)
    rows=[]
    for k,it in product(a.method.unique(),(10,16)):
        x=a[(a.method==k)&(a.it==it)&(a.phi>=0)];q=r[(r.method==k)&(r.it==it)&(r.phi>=0)]
        rows.append([k,it,x['rank'].iloc[0],x.calls.iloc[0],x.cpu.mean(),x.miss.sum(),x.false.sum(),x.nr.sum(),x.npairs.sum(),meanabs(q[['err0','err1']]),meanabs(q.errshift),x.errmax.max(),x.dmax.max()])
    t=pd.DataFrame(rows,columns='method it rank calls cpu miss false nr npairs abs shift errmax dmax'.split())
    t.to_csv('../scores/extra_all.csv',index=False)
    print(t.round(4).to_string(index=False));print(a[a.it==10].round(4).to_string(index=False))
if __name__=='__main__':run()
