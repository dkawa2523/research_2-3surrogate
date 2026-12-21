from basis import *
import hashlib
import pandas as pd
from pathlib import Path

def calibration(sp):
    L=sp.stiffness(0)+a0*sp.multiply(0,0,sp.A)
    return spsolve(L,sp.F),spsolve(L+.5*b0*sp.multiply(0,0,sp.B),sp.F)

def fit(sp,base,second):
    # Energy balance, independent of pressure variations.
    def work(u,M):return np.vdot(u,M@u).real
    A,B=sp.multiply(0,0,sp.A),sp.multiply(0,0,sp.B)
    diffusion=sp.stiffness(0)
    a=(np.vdot(base,sp.F).real-work(base,diffusion))/work(base,A)
    b=2*(np.vdot(second,sp.F).real-work(second,diffusion+a*A))/work(second,B)
    return a,b

def predict(sp,records,d,case):
    a,b=fit(sp,*records)
    base=records[0];m,coef=drives[case]
    profile=sp.templates[d]
    F=b*coef*(sp.multiply(m,0,profile)@base)
    x=spsolve(sp.stiffness(m)+a*sp.multiply(m,m,sp.A),-F)
    full=-2*np.vdot(x,F).real
    q0=np.vdot(sp.F,base).real
    # Upper bound from continuous, unprojected coefficient envelopes over r,z
    ratio=abs(b)*.94*1.29/(a*.74)
    energies=sp.decompose(m,x)
    return x, dict(m=m,q0=q0,q2=full,limit=ratio,a=a,b=b,
           radial=(energies[0]/energies.sum())**.5,swirl=(energies[1]/energies.sum())**.5,
           transverse=(energies[:2].sum()/energies.sum())**.5)

if __name__=='__main__':
    rows=[];bag={}
    for L,K,M in configs:
        sp=Space(L,K)
        obs=calibration(sp)
        for d in range(2):
            for case in drives:
                idx='s'+str(len(rows));x,data=predict(sp,obs,d,case)
                assert abs(data['a']-a0)+abs(data['b']-b0)<1e-8
                assert data['limit']*max(amplitudes)<1
                bag[idx]=x;bag[idx+'base']=obs[0]
                rows.append(dict(idx=idx,L=L,K=K,M=M,d=d,case=case,**data))
    pd.DataFrame(rows).to_csv('pre.csv',index=False)
    np.savez('pre.npz',**bag)
    Path('pre.sha').write_text(''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+' '+f+'\n'
                               for f in ['basis.py','forecast.py','pre.csv','pre.npz','protocol.md']))
