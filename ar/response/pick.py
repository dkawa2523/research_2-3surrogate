from plans import *
import pandas as pd
def last(k):
    j,C,ix,cost=list(load(k,151))[-1]
    return C,ix
def fast(C,ix,A):
    mat=boxes(A,ix)
    n=np.exp((np.stack([a@c[:,:216] for a,c in zip(mat,C)],-1)@modes(grid())).reshape(-1,12,18,32))
    return read_n(n)
def choose():
    C,ix=last('warm_goal')
    t0=time.process_time()
    rng=np.random.default_rng(9300)
    A=rng.uniform([-.98,-.98,.45,-1.,.70],[.98,.98,1.,.45,1.],(4096,5))
    def scan(t):
        return np.concatenate([fast(C,ix,a*[1,1,t,t,t]) for a in np.array_split(A,64)])
    lo,hi=scan(.5),scan(1.)
    cost=time.process_time()-t0
    ids=[]
    for u,v in it.product([1,-1],repeat=2):
        allow=(A[:,0]*u>0)&(A[:,1]*v>0)&(lo*hi<0)
        print('eligible',sum(allow))
        assert allow.any()
        ids.append(int(np.argmax(np.where(allow,np.minimum(abs(lo),abs(hi)),-1.))))
    print('CPU screening',cost,'selected',ids,'lo/hi',lo[ids],hi[ids])
    np.savetxt('picked.csv',A[ids],delimiter=',')
    pd.DataFrame(np.c_[A,lo,hi,np.isin(np.arange(len(A)),ids)],columns='q b d s v half full selected'.split()).to_csv('candidates.csv',index=False)
if __name__=='__main__':choose()
