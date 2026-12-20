"""The forecasting step intentionally takes only the raw input array.
It has no key file, truth, target geometry, or calibrated 3D outcomes as arguments."""
from physics import *
from pathlib import Path
from multiprocessing import Pool
import hashlib
import pandas as pd
from time import time
depthlist=np.arange(2,47,4)
def one(item):
    index,Y=item
    (m,G,X,y),t,scale,Cz,Cq,rho,sigma,a0,eta=weight(Y)
    if min(D@m)<=0:
        raise ValueError('bad mean')
    xx=fitX(X,y);xg=fitX(X,y,gamma=eta/a0,a0=a0)
    xfix=fitX(X,y,gamma=.001,a0=a0)
    xone=fitX(X,y,count=1)
    wt=np.tile(np.sqrt((2*np.arange(48)+1.)/48.),7)
    xa=nnls(X*wt[:,None],y*wt)[0]
    u=t[1]/q[1]
    ref=reference(m,u); J0=jacfit(t,G,X,y,xx)
    F0=inv(m,B@xx)
    # Also predict whether an average-position weighting helps using the same linear sensitivity
    Favg=inv(m,B@xa)
    w=wt[:48]**2
    Ja=jacfit(t,G,X,y,xa,w)
    rows=[];encoded=[]
    fixed=[pack(m,x) for x in (xx,xone,xg,xfix,xa)]
    for b in depthlist:
        x1=fitX(X,y,b)
        raw,bias=difference(t,G,X,y,b,xx,x1,ref,J0,F0,scale,Cz,Cq)
        ar,ab=difference(t,G,X,y,b,xx,xa,ref,J0,F0,scale,Cz,Cq,(Favg,Ja))
        ratio=credibility(t,m,Cz,Cq,scale,a0,b)
        xb=pack(m,x1);xbr=pack(m,fitX(X,y,b,eta/a0,a0))
        rows.append([index,b,rho,sigma,eta/a0,raw,bias,raw+bias,ar,ab,ar+ab,ratio,norm(ref[0][:,b])**2])
        encoded.append(fixed+[xb,xbr])
    return rows,encoded
def run():
    data=np.load('data/inputs.npy')
    rows=[];enc=[];t0=time()
    with Pool(4) as pool:
        for i,(r,e) in enumerate(pool.imap(one,enumerate(data),chunksize=3)):
            rows.extend(r);enc.extend(e)
    df=pd.DataFrame(rows,columns='row b rho estimated gamma raw correction score avgRaw avgCorrection avgScore ratio denom'.split())
    df.to_csv('data/forecasts.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':5})
    packdata=b''.join(x for sets in enc for x in sets)
    assert len(packdata)==len(rows)*7*256
    p=Path('data/frozen.bin')
    p.write_bytes(packdata)
    with open('data/seal.txt','w') as f:
        for x in ['data/forecasts.csv.gz','data/frozen.bin','physics.py','blind.py','plan.txt']:
            print(hashlib.sha256(Path(x).read_bytes()).hexdigest(),x,file=f)
    print(len(rows),'pre-3D forecasts',time()-t0,flush=True)
    print(Path('data/seal.txt').read_text())
if __name__=='__main__':run()
