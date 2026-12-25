from model49 import *
from dataclasses import replace
# New sets separate from eight 2D pilot cases.
media.extend([(0,.365,.006,.49,3500.,1),(1,.612,.972,.84,480000.,0),(1,.418,.017,.125,14500.,0),(0,.573,.74,.055,105000.,1)])
tests=[8,9,10,11]
pars49=[((21,37,51),18,31,39,79,15,(22,149)),
        ((30,46,62),31,37,45,85,17,(12,152)),
        ((44,62,79),46,24,46,86,12,(32,168)),
        ((23,39,55),28,34,44,81,15,(18,126))]
geo=[make(*a) for a in pars49]
def public(k):
    l,_,gamma,a=media[k][:4]
    walls(gamma,a)
    return l
def acquire(k):
    tic=process_time()
    l=public(k)
    x,z=exact(k,'ax')(base,.72)
    t=process_time();h,u=exact(k,'ax',False)(base,7.5)
    dt=process_time()-t
    print(k,z[-1],u[6],max(z[1:6]),max(u[1:6]),flush=True)
    np.savez(f'design49/rec{k}.npz',a=x,h=h,ca=t-tic,ch=dt)
if __name__=='__main__':
    for k in tests:acquire(k)
