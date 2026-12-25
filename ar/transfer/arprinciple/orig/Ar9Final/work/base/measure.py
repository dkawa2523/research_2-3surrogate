"""Axisymmetric m=0 only. Two nonlinear backgrounds, one auxiliary response on each."""
import sys
sys.path.insert(0,'api')
import model53 as m
import public as q
import pandas as pd, numpy as np
from multiprocessing import Pool
from time import process_time as cpu
from pathlib import Path
from dataclasses import replace
from itertools import product
L=m.physics.Loops
B=L(tuple(q.coil),0,q.cZ,0,0)
C=L((q.ar,),0,q.rZ,0,0)
D=L((.041,),0,.017,0,0)
G=L((.033,.05,.067,.084),0,.031,0,0)
def sample(i,I,d=B,r=C,u=0,probe=True):
    em=m.getop('ax2')
    assert em.mmax==0 and em.mesh.nt==1
    setup,field=em.setup,em.field
    if u:
        Z,_,_,_,zero,h=setup(d)
        hx=h+u*setup(r)[-1]
        em.setup=lambda _:(Z,-1j*q.omega*hx,0.,0.,zero,hx.conj())
    last=[]
    def track(*args):
        out=field(*args)
        last[:]=[out[2]/I,out[3]/I]
        return out
    em.field=track
    t=cpu()
    try:
        x,info=m.forward(m.ks[i],lambda n:m.hidden(i,n),d,I,'ax2',2e-9)
    finally:
        em.setup=setup;em.field=field
    n,T=x[:2]
    rho=m.physics.me*(m.physics.gas.collision(T)+1j*q.omega)/(m.physics.scale*m.physics.e**2*n)
    assert np.allclose(.5*rho.real*abs(I*last[0])**2,x[2])
    mid=cpu()
    j=field(n,T,m.physics.gas,r,1.)[2] if probe else np.zeros_like(last[0])
    return [x[...,0],last[0][...,0],j[...,0],rho[...,0],last[1]], [mid-t,cpu()-mid,max(info[1:6]),info[6]]
def record(job):
    i,mode=job
    rows=[];records=[]
    if mode in ['train','half']:
        step=.20 if mode=='train' else .10
        for I,sg in product(q.probes,[-1,1]):
            x,v=sample(i,I,u=step*sg)
            rows.append([i,mode,I,sg,*v]);records.append(x)
        a=[np.array(t).reshape(3,2,*np.shape(t[0])) for t in zip(*records)]
        np.savez(('spec/pair' if mode=='train' else 'hold/half')+str(i)+'.npz',step=step,X=a[0],J=a[1],JR=a[2],rho=a[3])
    if mode=='test':
        for I in [7.,10.,17.]:
            for name,d,r,u in [('base',B,D,0),('real-',B,D,-.08),('real+',B,D,.08),
                ('imag-',B,D,-.08j),('imag+',B,D,.08j),
                ('pass',replace(B,ar=D.radii[0],zr=D.zc),D,0),
                ('move',G,D,0),('move_pass',replace(G,ar=D.radii[0],zr=D.zc),D,0)]:
                x,v=sample(i,I,d,r,u,probe=name=='base')
                rows.append([i,mode,I,name,*v])
                np.savez('hold/%d_%d_%s.npz'%(i,I,name),X=x[0],J=x[1],JR=x[2],rho=x[3],y=x[4])
    print(i,mode,round(sum(a[-4]+a[-3] for a in rows),3),flush=True)
    return rows
if __name__=='__main__':
    t=cpu();m.getop('ax2');cold=cpu()-t
    with Pool(6) as p:
        for mode,idx in [('train',range(8)),('half',[0,3]),('test',[0,2,3,5])]:
            rows=sum(p.map(record,product(idx,[mode])),[])
            df=pd.DataFrame(rows,columns='i mode I s nonlinear auxiliary residual W'.split())
            df['cold']=cold
            df.to_csv('output/cost_'+mode+'.csv',index=False)
