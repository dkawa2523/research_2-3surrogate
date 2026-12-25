"""Exploratory RF-current versus absorbed-power intervention.
Run python control.py 3 in the evaluation copy for a new reference solve.
Only the simulation truth for diagnostic and controlled comparisons needs 3D solves.
"""
import sys, os, time, multiprocessing as mp
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'arprinciple'
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
os.environ.update(MM65='11', NK65='7', NODES66='7,11,17', AXDIR='ax0.45', B='0.45',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
sys.path.insert(0,str(BASE))
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from diagnostics import avg, bottom, weights
from angular import amp,wall,grid,coil,predict
from common import engine

R=.15
Robs=R*17/18
x0=np.array([-.63,.54,-.37,.28, .66,.91,.77,1.25,.45])  # archived prospect.points[0]
I0=float(amp(x0))
model=None

def input_at(j,t):
    x=x0.copy()
    x[-1]+=j*np.pi/2
    x[0]+=t/.4
    return x

def metrics(y,w):
    # y=(field,depth,radius,angle). Particle loss is integrated over a common disk.
    P=avg(y[2].mean(-1))*np.pi*R**2*.1
    flux=bottom(y[None],w[None])[0]
    B=flux.mean(-1)@weights(flux.shape[0])*np.pi*Robs**2*1.e17
    full=flux.mean(-1)@np.diff(np.linspace(0,1,flux.shape[0]+1)**2)*np.pi*R**2*1.e17
    assert P>0 and B>0 and full>0
    return dict(power_W=P,disk_rate_s=B,full_rate_s=full)

def simulate(job):
    global model
    g,j,t,stage=job
    begin=time.process_time()
    if model is None:model=engine()
    lab=model;x=input_at(j,t)
    em=lab.m.getop(g);em.last=None;m=em.mesh
    w=wall(x,m)
    lab.update(3.,w)
    y,z=lab.m.forward(17,lambda n: lab.loss(n,0.),coil(lab,x),amp(x),g,2.e-11)
    assert np.isfinite(y).all() and y[:3].min()>0 and max(abs(z[1:6]))<2e-7 and abs(z[7])<2e-8 and not em.failures
    np.testing.assert_allclose(lab.ph.gas.wallmul(m),w)
    values=metrics(y,w)
    np.testing.assert_allclose(values['power_W'],z[6],rtol=2e-8)
    row=dict(grid=g,j=j,stage=stage,t=t,current_A=float(amp(x)),**values,bal=max(abs(z[1:6])),rf=abs(z[7]),cpu_s=time.process_time()-begin)
    print(g,j,stage,'power',values['power_W'],'CPU',row['cpu_s'],flush=True)
    return row

def archive(g,j):
    # Reference +0.05% side for derivative estimates; no learning.
    with np.load(HERE/'check'/f'{g}{j}.npz') as z:
        np.testing.assert_allclose(z['x'],input_at(j,.0005))
        return metrics(z['fields'],z['w'])

def truth(workers):
    keys=[(g,j) for g in ['V','M'] for j in range(4)]
    def write():
        pd.DataFrame(records).to_csv(HERE/'solves.csv',index=False)
    with mp.get_context('fork').Pool(workers) as pool:
        records=pool.map(simulate,[(g,j,0.,'center') for g,j in keys],chunksize=1)
        write()
        at0=dict(zip(keys,records))
        targets={(g,j):.5*(at0[g,j]['power_W']+at0[g,(j+2)%4]['power_W']) for g,j in keys}
        previous={(g,j):dict(t=.0005,**archive(g,j)) for g,j in keys}
        current=at0.copy()
        for ii in range(1,6):
            jobs=[];active=[]
            for k in keys:
                a,b=previous[k],current[k];pt=targets[k]
                if abs(b['power_W']/pt-1.)<1.e-9:continue
                slope=(b['power_W']-a['power_W'])/(b['t']-a['t'])
                t=b['t']+(pt-b['power_W'])/slope
                assert abs(t)<.005
                active.append(k);jobs.append((*k,t,'match'+str(ii)))
            if not jobs:break
            vals=pool.map(simulate,jobs,chunksize=1)
            records.extend(vals);write()
            for k,v in zip(active,vals):
                previous[k],current[k]=current[k],v
        assert max(abs(current[k]['power_W']/targets[k]-1) for k in keys)<1e-9

if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1].isdigit():
    truth(int(sys.argv[1]))

def contrast(m,j,k,a,b,c,d,target):
    def log(r,s,field='disk_rate_s'):
        return 100*np.log(s[field]/r[field])
    return dict(method=m,pair=j,beta_rad=x0[-1]+j*np.pi/2,grid_or_seed=k,
        target_W=target,center_A=I0,center0_W=a['power_W'],center1_W=b['power_W'],
        adjusted0_A=c['current_A'],adjusted1_A=d['current_A'],
        fixedI0_rate_s=a['disk_rate_s'],fixedI1_rate_s=b['disk_rate_s'],
        fixedP0_rate_s=c['disk_rate_s'],fixedP1_rate_s=d['disk_rate_s'],
        logI_pct=log(a,b),logP_pct=log(c,d),
        exactI_pct=100*(b['disk_rate_s']/a['disk_rate_s']-1),
        exactP_pct=100*(d['disk_rate_s']/c['disk_rate_s']-1),
        fullI_log_pct=log(a,b,'full_rate_s'),fullP_log_pct=log(c,d,'full_rate_s'),
        maxP_mismatch=max(abs(v['power_W']/target-1) for v in [c,d]))

def model_pair(coef,seed,j,target=None):
    # One-dimensional root only on the saved response surface, no physics solve.
    def at(k,t):
        x=input_at(k,t);w=wall(x,grid())
        return dict(current_A=float(amp(x)),**metrics(predict(coef,x[None])[0],w))
    a=at(j,0.);b=at(j+2,0.)
    if target is None:
        target=.5*(a['power_W']+b['power_W']);name='frozen_self'
    else:name='frozen_commonV'
    def corrected(k):
        t=brentq(lambda t:at(k,t)['power_W']-target,-.09,.09,xtol=1e-13)
        return at(k,t)
    return contrast(name,j,seed,a,b,corrected(j),corrected(j+2),target)

def analyze(do_truth=True):
    rows=[]
    with np.load(HERE/'frozen.npz') as fit:
        for seed in [87,242,601]:
            for j in [0,1]:
                rows.append(model_pair(fit['part-recover_'+str(seed)],seed,j))
        if do_truth:
            solves=pd.read_csv(HERE/'solves.csv')
            for g in ['M','V']:
                for j in [0,1]:
                    pair=[]
                    for k in [j,j+2]:
                        z=solves[(solves.grid==g)&(solves.j==k)].to_dict(orient='records')
                        pair.append((z[0],z[-1],archive(g,k)))
                    (a,c,a1),(b,d,b1)=pair
                    target=.5*(a['power_W']+b['power_W'])
                    out=contrast('reference',j,g,a,b,c,d,target)
                    assert out['maxP_mismatch']<1.e-9
                    def taylor(x,x1):
                        dp=np.log(x1['power_W']/x['power_W'])
                        dy=np.log(x1['disk_rate_s']/x['disk_rate_s'])
                        return np.log(x['disk_rate_s'])+dy/dp*np.log(target/x['power_W'])
                    out['taylor_logP_pct']=100*(taylor(b,b1)-taylor(a,a1))
                    out['proportional_logP_pct']=out['logI_pct']-100*np.log(b['power_W']/a['power_W'])
                    rows.append(out)
                    if g=='V':
                        for seed in [87,242,601]:
                            rows.append(model_pair(fit['part-recover_'+str(seed)],seed,j,target))
    tab=pd.DataFrame(rows)
    tab.to_csv(HERE/('control.csv' if do_truth else 'self.csv'),index=False)
    print(tab[['method','pair','grid_or_seed','target_W','logI_pct','logP_pct','fullI_log_pct','fullP_log_pct','maxP_mismatch']].to_string(index=False))
    if do_truth:
        print(tab[tab.method=='reference'][['pair','grid_or_seed','exactI_pct','exactP_pct','taylor_logP_pct','proportional_logP_pct']].to_string(index=False))

if __name__=='__main__':analyze('--forecast-only' not in sys.argv)
