from score import *
def location(n):
    # Exact partition into three axial by three radial bands.
    nz,nr,nt=n.shape[-3:]
    mass=n*(np.arange(nr)+.5)[None,:,None]
    w=mass/mass.sum(axis=(-3,-2,-1),keepdims=True)
    c=(200*w*np.cos((np.arange(nt)+.5)*2*np.pi/nt)).sum(-1)
    r=bins(nr,3,2)*np.diff(np.linspace(0,1,4)**2)[:,None]/np.diff(np.linspace(0,1,nr+1)**2)[None]
    z=bins(nz,3,1)*nz/3
    region=z@c@r.T
    np.testing.assert_allclose(region.sum((1,2)),read_n(n),rtol=1.e-10,atol=1.e-10)
    return region[1::2]-2*region[::2]
def main():
    subprocess.run(['sha256sum','--quiet','-c','prior.sha256'],check=True)
    A=A0()
    scores=pd.read_csv(out/'summary.csv')
    assert len(A)==40 and sum((ROOT/f'ref/{g}{i}.npz').exists() for i in range(40) for g in ('M','V'))==80
    assert len(pd.read_csv('budget.csv'))==95
    Xn={g:np.stack([np.load(ROOT/f'ref/{g}{i}.npz')['x'][0] for i in range(40)]) for g in ['M','V']}
    regions={'M':location(Xn['M']),'V':location(Xn['V'])}
    summary=[]
    for key,j,calls,t,fn in trial(A):
        if j!=15 and (key!='Taylor' or j<3):continue
        name=key if key!='Taylor' else key+str(j)
        X=fn()
        regions[name]=location(np.exp(X[:,0]))
    for name,h in regions.items():
        for i,x in enumerate(h):
            w=regions['V'][i];ix=np.unravel_index(abs(x).argmax(),x.shape)
            jw=np.unravel_index(abs(w).argmax(),w.shape)
            summary.append([name,i,*ix,x[ix],*jw,w[jw],ix==jw,np.linalg.norm(x-w)/np.linalg.norm(w),*x.ravel()])
    pd.DataFrame(summary,columns='method ray z r signed zV rV signedV same relative'.split()+['z%d_r%d'%(j,k) for j in range(3) for k in range(3)]).to_csv(out/'regions.csv',index=False)
    Z=pd.read_csv(out/'errors.csv')
    report=[]
    for arm in arms:
        f=np.load(ROOT/f'models/{arm}_151.npz')
        _,ix=last(arm)
        B=boxes(design(151),ix)
        ncols=sum(map(len,ix))
        report.append([arm,ncols,ncols*864,max(np.linalg.cond(b) for b in B if b.shape[1]>0),f['logs'][-1,3],f['logs'][-1,4],f['logs'][-1,5]])
    print('number of field coefficients',report[0][:3])
    pd.DataFrame(report,columns='arm columns parameters maxcond last_residual last_step scoring_cpu'.split()).to_csv(out/'basis.csv',index=False)
    for g,n in Xn.items():
        # First harmonic of n and shape-only normalized density.
        density=n/n.mean(axis=(1,2,3),keepdims=True)
        p=detail(n);print(g,'eta',np.round(p[3],1))
    print('All projection and hash tests passed')
if __name__=='__main__':main()
