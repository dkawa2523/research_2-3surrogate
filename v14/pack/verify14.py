from fit14 import *
from demo14 import predict,geometry,save_model
import json
def verify_all():
    check()
    for f in ['data/hold.sha','data/new.sha','data/final.sha','data/robust.sha']:
        for line in Path(f).read_text().splitlines():
            sha,fn=line.split();assert hashlib.sha256(Path(fn).read_bytes()).hexdigest()==sha,fn
    assert len(pd.read_csv('data/out.csv.gz',usecols=['b']))==99360
    a=pd.read_csv('data/robust.csv')
    d=Path('data/robust.bin').read_bytes()
    assert len(d)==40*4*256
    e=a.groupby(['task','method']).error.median()*100
    assert abs(e['hidden','integralNN']-.002323)<1e-6
    assert abs(e['hidden','localNN']-.005627)<1e-6
    assert abs(e['FE1','integralNN']-.001575)<1e-6
    verifyhold()
    print('SHA256 and primary medians verified.')
    w=geometry(*cfg);n=0;worst=0
    integ=__import__('integrated14');integ.size2=cfg;integrals.cache_clear()
    mat=model(keysother()[0],True)
    z=direct_integrated(mat,[b*2 for b in bl])[caps[-1]][:,::2]
    for i,key in enumerate(keysother()):
        for j,task in enumerate(['FE1','hidden']):
            Y=source(key,task)
            blob=save_model(Y)
            start=(i*8+j*4+2)*256
            assert d[start:start+256]==blob
            n+=1
            if i==0 and j==1:
                for k,b in enumerate(bl):
                    for h,f in enumerate(source_fields()):
                        val=predict(blob,b,f,w)
                        y=idctn((z[k]*dctn(f,norm='ortho').ravel()).reshape(48,28,24),axes=(-2,-1),norm='ortho')
                        old=a[(a.seed==key[2])&(a.task==task)&(a.method=='integralNN')&(a.b==b)&(a.type==h)].error.iloc[0]
                        worst=max(worst,abs(norm(val-y)/norm(y)-old))
    assert worst<1e-12
    print(n,'records byte identical. Six volumes max absolute metric difference',worst)
    r=pd.read_csv('../extra/reaction14.csv')
    assert r.query('depths==16 and modes==3')['rank'].min()==47
    assert json.loads(Path('../extra/spatial_checks.json').read_text())['polar40']['unavoidable_worst_relative_L2']>.09
    print('Checks complete')
if __name__=='__main__':verify_all()
