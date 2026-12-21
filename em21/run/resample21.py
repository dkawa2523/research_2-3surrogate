"""Reselect top quarter within each resample. Effects in error percentage points."""
from choice_stats21 import *
from stats21 import m,auc
from scipy.stats import rankdata
from numpy.random import default_rng
def test(a,b,sc,name):
    q=len(a)
    r=default_rng(229)
    idx=r.integers(0,q,size=(20000,q))
    allidx=np.vstack([np.arange(q),idx])
    o=np.argsort(-sc[allidx],axis=1,kind='stable')
    k=q//4
    benefit=(a-b)[allidx]
    dif=np.take_along_axis(benefit,o,axis=1)[:,:k].sum(1)/q
    for key,h in [('vs TM',dif),('vs random',dif-benefit.mean(1)*k/q)]:
        print(name,key, np.round([h[0],*np.quantile(h[1:],[.025,.975])],6))
    print('achieved, best',a.mean()-dif[0],a.mean()-np.sort(a-b)[-k:].sum()/q)
if __name__=='__main__':
    y=pd.read_csv('choice_pre21.csv').query('noise==0').groupby('c').mean(numeric_only=True)
    for a,b in [('tm4','both4'),('std','std2')]:
        for s in ['score','at']:
            test(gmean(e[a,12]),gmean(e[b,10]),y[s].values,a+s)
    print('random seed 97', e['both4',10].where(np.repeat(np.isin(np.arange(64),default_rng(97).permutation(64)[:16]),4),e['tm4',12]).mean())
    f=pd.read_csv('out21.csv').query('drive=="h" and n==10').pivot(index='i',columns='k',values='err')*100
    for a,b in [('tm','both'),('tm4','both4')]:
        test(gmean(f[a]),gmean(f[b]),m.groupby('group').score.mean().values,a)
    r=default_rng(813);a=[]
    for rep in range(4000):
        ids=(4*r.integers(48,size=(48,1))+np.arange(4)).ravel()
        gt=(f.te<f.tm).values[ids]
        a.append([auc(m[k].values[ids],gt) for k in ['score','at','unweighted']])
    a=np.array(a)
    print('AUC 95% and difference vs height and global',np.quantile(np.c_[a,a[:,0]-a[:,1],a[:,0]-a[:,2]],[.025,.975],axis=0))
