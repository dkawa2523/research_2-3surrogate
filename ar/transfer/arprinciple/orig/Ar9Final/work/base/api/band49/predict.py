"""Post-hoc continuation from stored low-power fields and four fixed-current forecasts.
No 3D references are used in this module. All currents in A, power densities in W/m^3.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from math import comb
from time import process_time
amp=np.array([8.5,10.,13.,17.])
columns=[f'd{i}' for i in range(9)]
def contrast(v):
    return (v[1,...,:8]-v[0,...,:8])*100/v.mean(0)[...,8,None]
def label(l,h):
    return np.where((l*h<0)&(np.minimum(abs(l),abs(h))>=2),np.sign(l),0.)
def rows():
    w=pd.read_csv('W.csv').assign(W=.72)
    w=pd.concat([w,pd.read_csv('offset.csv')]).sort_values(['k','j','W','p'])
    for k,b in np.ndindex(2,2):
        m=np.load(f'../hold/main{k}{b}n12.npz')
        d=np.load(f'../hold/direct{k}{b}.npz')
        for h in range(4):
            j=h+4*b
            data=w[(w.k==k)&(w.j==j)]
            anchor={p:(x.I.to_numpy(),x[columns].to_numpy()) for p,x in data.groupby('W')}
            np.testing.assert_allclose(anchor[.72][0],m['L'][h,:,0],atol=1.e-9)
            yield k,j,anchor,m['V'][h],d['V'][h]
def realroots(c,start,end):
    z=np.polynomial.polynomial.polyroots(c)
    return np.sort(z.real[(abs(z.imag)<1.e-7)&(z.real>=start-1e-8)&(z.real<=end+1e-8)])
def anchorfit(a,fp,v,amp=amp,axis='fold',out='log',anchor=True):
    # q[i,r,s] with r in ascending powers and s in [0,8].
    a=np.asarray(a); assert a.max()<=7.
    anchor_I=a.copy()
    if axis=='shared':a=np.repeat(a.max(),2);anchor_I=a.copy()
    if axis=='common':a=np.repeat(a.min(),2)
    q=[]
    for i in range(2):
        t=np.r_[anchor_I[i],amp] if anchor else amp
        p=np.vstack([fp[i],v[i]]) if anchor else v[i]
        y={'raw':p,'log':np.log(p),'rf':p/(t[:,None]**2)}[out]
        x=t-a[i] if axis=='plain' else np.sqrt(t-a[i])
        q.append(np.linalg.solve(np.vander(x,N=len(x),increasing=True),y))
    q=np.stack(q)
    m=q.shape[1]-1
    def ev(t):
        t=np.asarray(t)
        x=t[...,None]-a
        if axis!='plain': x=np.sqrt(x)
        val=np.einsum('irj,...ir->i...j',q,x[...,None]**np.arange(m+1))
        if out=='log':return np.exp(val)
        if out=='rf':return val*t[...,None]**2
        return val
    # Form exactly the degree <=2m polynomial of w=x0+x1 when x_i=sqrt(I-a_i).
    # x0=(w-delta/w)/2, x1=(w+delta/w)/2. Polynomial is for p1-p0,
    # log(p1/p0), or (p1-p0)/I^2. In all cases its sign selects the placement.
    if axis=='plain':
        # non-singular baseline with the same samples as the fold fit
        c=np.zeros((m+1,8))
        for i,sign in enumerate([-1,1]):
            for r in range(m+1):
                for l in range(r+1):c[l]+=sign*comb(r,l)*(-a[i])**(r-l)*q[i,r,:8]
        rts=[realroots(c[:,s],7.,17.) for s in range(8)]
    else:
        delta=a[0]-a[1]
        c=np.zeros((2*m+1,8))
        for i,sign in enumerate([-1,1]):
            for r in range(m+1):
                for l in range(r+1):
                    c[m+r-2*l]+=sign*comb(r,l)*(sign*delta)**l/2**r*q[i,r,:8]
        low,high=[np.sqrt(x-a).sum() for x in (7.,17.)]
        rts=[]
        for s in range(8):
            u=realroots(c[:,s],low,high)
            rts.append(a[0]+((u-delta/u)*.5)**2)
    return ev,rts
def baseline(v,direct,method):
    d=contrast(v)
    if method=='direct':v=direct[:,1:];d=contrast(v)
    r=d*v.mean(0)[:,8,None]/amp[:,None]**2
    c=np.linalg.solve(np.vander(np.log(amp),increasing=True),r)
    rts=[np.exp(realroots(c[:,s],np.log(7.),np.log(17.))) for s in range(8)]
    if method=='direct':lo=contrast(direct[:,0])
    elif method=='upper_only':lo=d[0]
    elif method=='plus':lo=np.full(8,2.)
    elif method=='extrapolation':
        co=np.linalg.solve(np.vander(np.log(amp),increasing=True),d)
        lo=np.log(7.)**np.arange(4)@co
    else: raise ValueError
    return lo,d[-1],rts
def compute():
    tab=[];cost=[];bad=[]
    for k,j,data,v,direct in rows():
        for name in ['log','raw','rf','plain','shared','common','no_anchor','omit85','omit10','W54','W90','direct','extrapolation','upper_only','plus']:
            a,p=data[{'W54':.54,'W90':.90}.get(name,.72)]
            if a.max()>7.:
                bad.append([k,j,name,a.max()]);continue
            start=process_time()
            P=np.full((2,9),np.nan)
            if name in ['direct','extrapolation','upper_only','plus']:
                d0,d1,rts=baseline(v,direct,name)
                if name=='direct':P=direct[:,0]
            else:
                select=np.arange(4)!=dict(omit85=0,omit10=1).get(name,-1)
                ev,rts=anchorfit(a,p,v[:,select],amp[select],axis=name if name in ('plain','shared','common') else 'fold',out=name if name in ('raw','rf') else 'log',anchor=name!='no_anchor')
                P=ev(7.)
                d0=contrast(P)
                d1=contrast(v[:,-1])
            labs=label(d0,d1)
            cost.append([k,j,name,process_time()-start])
            for s,rs in enumerate(rts):
                if name=='upper_only':rs=rs[rs>=8.5]
                if name not in ['direct','extrapolation','upper_only','plus']:
                    if len(rs)>0:
                        fitted=ev(rs)
                        assert abs(fitted[0,:,s]-fitted[1,:,s]).max()<1.e-3
                tab.append([k,j,s,name,a.max(),labs[s],d0[s],d1[s],len(rs),rs[0] if len(rs) else np.nan,rs[-1] if len(rs) else np.nan,*P[:,s],*P[:,8]])
    pd.DataFrame(tab,columns='k j s model a pred d7 d17 n root last p0 p1 L0 L1'.split()).to_csv('pred.csv',index=False)
    if not Path('cost.csv').exists():pd.DataFrame(cost,columns='k j model cpu'.split()).to_csv('cost.csv',index=False)
    pd.DataFrame(bad,columns='k j model a'.split()).to_csv('closed.csv',index=False)
if __name__=='__main__':compute()
