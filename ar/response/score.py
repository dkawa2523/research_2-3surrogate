from frozen import *
import subprocess
out=ROOT/'results'
def norm2(z):
    return np.sqrt((z**2*(np.arange(z.shape[-1])+.5)).sum((-2,-1)))
def norm3(z):
    return np.sqrt((z**2*(np.arange(z.shape[-2])+.5)[None,:,None]).sum((-3,-2,-1)))
def detail(n):
    z=read_n(n)
    fields=2*harmonic(n,1).real
    delta=fields[1::2]-2*fields[::2]
    eta=100*norm2(delta)/norm2(fields[1::2])
    u,v=z[::2],z[1::2]
    return u,v,v-2*u,eta,delta
def baselines(A):
    rows=[];D={};sets=list(tests())
    for g in ['M','V']:
        X=[]
        for j,a in enumerate(A):
            with np.load(ROOT/f'ref/{g}{j}.npz') as d:
                np.testing.assert_allclose(d['a'],a)
                x=d['x'];y=d['y'];w=d['w']
                m=grid(x.shape[2],x.shape[1],x.shape[3])
                np.testing.assert_allclose(w,wall_at(a,m))
                assert np.max(abs(y[1:6]))<2.e-7 and abs(y[7])<2.e-8
                X.append(x[:2])
                rows.append([g,j,*sets[j][:3],float(current(native(a)[0])),w.min(),w.max(),x[0].min(),x[0].max(),x[1].min(),x[1].max(),read_n(x[0]),max(abs(y[1:6])),abs(y[7]),y[6],float(d['cpu'])])
        D[g]=np.stack(X)
    tab=pd.DataFrame(rows,columns='mesh id ray group t I wmin wmax nmin nmax Tmin Tmax C defect em watts cpu'.split())
    tab.to_csv(out/'truth.csv',index=False)
    z=pd.DataFrame({k:tab[(tab.mesh=='M')&(tab.t==1.)][k].values for k in ['ray','group']})
    for g in D:
        h,f,d,eta,_=detail(D[g][:,0])
        z[g+'half']=h;z[g+'full']=f;z[g+'H']=d;z[g+'eta']=eta;z[g+'flip']=(h*f<0)
    z['strong']=(z.Meta>20)&(z.Veta>20)
    reliable=lambda v,m:(v*m>0)&(abs(v)>abs(v-m))
    z['stable']=reliable(z.Vhalf,z.Mhalf)&reliable(z.Vfull,z.Mfull)
    z.to_csv(out/'rays.csv',index=False)
    return D,z
def main():
    subprocess.run(['sha256sum','--quiet','-c','prior.sha256'],check=True)
    A=A0();B=pd.read_csv('budget.csv').set_index(['arm','step']);P=pd.read_csv('pred.csv')
    D,Z=baselines(A);print(Z.round(4).to_string(index=False),flush=True)
    N=D['M'][:,0];T=D['M'][:,1];delta=detail(N)[-1]
    pool=[];fields=[]
    for k,j,calls,sec,fn in trial(A):
        b=B.loc[k,j];X=fn()
        assert b.sha==digest(X)
        n=np.exp(X[:,0]);temp=np.exp(X[:,1]/2)
        u,v,H,eta,d=detail(n)
        np.testing.assert_allclose(read_n(n),P[(P.arm==k)&(P.step==j)].C.values,rtol=1.e-11,atol=1.e-11)
        ang=lambda v:v-v.mean(-1,keepdims=True)
        e=100*norm3(n-N)/norm3(N);f=100*norm3(temp-T)/norm3(T)
        r=100*norm3(ang(n)-ang(N))/norm3(ang(N))
        g=100*norm2(d-delta)/norm2(delta)
        for a,t,m,h0 in zip(range(len(A)),e,f,r):fields.append([k,j,a,t,m,h0])
        for i in range(len(Z)):
            pool.append([k,j,i,calls,b.total,u[i],v[i],H[i],eta[i],u[i]*v[i]<0,g[i],*np.array([e,f,r])[:,2*i:2*i+2].mean(1)])
    pd.DataFrame(fields,columns='arm step case n T angular'.split()).to_csv(out/'per_input.csv',index=False)
    R=pd.DataFrame(pool,columns='arm step ray calls cpu half full H eta flip dN1 n T angular'.split()).merge(Z,on='ray')
    for g in ['M','V']:
        R[g+'Cerr']=(abs(R.half-R[g+'half'])+abs(R.full-R[g+'full']))/2
        R[g+'Herr']=abs(R.H-R[g+'H'])
    R['right']=R.flip==R.Vflip
    R.to_csv(out/'errors.csv',index=False)
    subsets={'fixed16':R.ray<16,'blind12':R.ray<12,'strong':(R.ray<16)&R.strong,'screen':R.ray>=16,'directed':R.group=='directed','box':R.group=='box','wall':R.group=='wall'}
    rows=[]
    for tag,mask in subsets.items():
        for (k,j),z in R[mask].groupby(['arm','step']):
            s=z[z.stable]
            rows.append(dict(setname=tag,arm=k,step=j,calls=z.calls.iloc[0],cpu=z.cpu.iloc[0],rays=len(z),**{n:z[n].mean() for n in ['VCerr','VHerr','MCerr','MHerr','n','T','angular','dN1']},worst=z.VHerr.max(),hits=z.right.sum(),ntrue=z.Vflip.sum(),found=(z.Vflip&z.flip).sum(),falsepos=(z.flip&(~z.Vflip)).sum(),stable=len(s),stable_hits=s.right.sum()))
    tab=pd.DataFrame(rows);tab.to_csv(out/'summary.csv',index=False)
    for typ,vals in [('cpu',[150,300,500,600]),('calls',[736,1114,1144,1320])]:
        r=pd.concat([tab[tab[typ]<=val].groupby(['setname','arm']).tail(1).assign(cap=val) for val in vals])
        r.to_csv(out/(typ+'.csv'),index=False)
    M=pd.read_csv('intervention.csv').merge(Z,on='ray')
    M['err']=abs(M.H-M.VH)
    base=M[M.omit=='none'][['arm','ray','H','err']].rename(columns={'H':'original','err':'baseline'})
    M=M.merge(base,on=['arm','ray']);M['effect']=abs(M.H-M.original);M['worsening']=M.err-M.baseline
    M.to_csv(out/'influence.csv',index=False)
    print(tab[(tab.step==15)|(tab.arm=='Taylor')].query('setname=="fixed16"').round(5).to_string(index=False))
    print('hash checks passed',len(B))
if __name__=='__main__':main()
