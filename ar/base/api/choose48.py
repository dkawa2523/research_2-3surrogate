"""Screen only by predicted 0.72 W current, no 3D truth used."""
from core48 import *
pars=[((20,35,50),16,29,38,73,14,(18,148)),((22,37,52),24,31,43,81,16,(39,169)),
      ((23,38,53),19,32,41,76,13,(14,142)),((19,35,51),23,30,40,77,15,(40,156)),
      ((23,39,55),26,33,43,79,16,(25,167)),((18,34,50),17,29,44,81,14,(19,142)),
      ((21,37,53),25,31,42,77,15,(26,136)),((24,39,54),22,32,37,72,16,(15,159))]
if __name__=='__main__':
    for k in [0,1]:
        f=dict(np.load(f'base48/record{k}.npz'))
        h,c=low(f,k,'C47');print('prep',c,flush=True)
        for j,a in enumerate(pars):
            v=[]
            for d in make(*a):
                i,i0,r,x,P=power(h,d,.72,7)
                v.extend([i,i0])
            print(k,j,np.round(v,4),flush=True)
        for w in [.28,.45,.55,.72,.9,1.2,1.55,2.2]:
            i,i0,r,x,P=power(h,make(*pars[0])[0],w,10);print(w,i,i0,r,flush=True)
