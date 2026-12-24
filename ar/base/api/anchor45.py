"""Axisymmetric acquisition at fixed total plasma power. NL44 pairs share the 7.5 A record."""
import confirm44 as B,twins44 as A
from branch import space
from physics import *
from types import FunctionType
from multiprocessing import Pool
from transport import reciprocal
def record(l,i):
    lib=[A,B][l];b=lib.Bpair[i];y=np.load(['twins','confirm'][l]+'/rec%.2f.npz'%b)
    return lib,b,y
def ctrl(l,i,d,w,g,hidden=False):
    lib,b,_=record(l,i)
    f=lib.make(b,g)
    run=FunctionType(space['compute'].__code__,f.__globals__,'power',space['compute'].__defaults__)
    return run((l,b),d,6.,g,target=w)
def acquire(ij):
    l,i=ij;lib,b,y=record(l,i)
    m=op('ax').mesh
    V=[];L=[];C=[]
    for w in [.72,4.,.035]:
        tic=process_time();r,z=ctrl(l,i,base,w,'ax');c=process_time()-tic
        beta,det=reciprocal.beta([y['X'][0],r])
        print(l,i,b,w,z[-1],beta,det,c,r[0].max(),r[1].min(),r[3].max(),flush=True)
        V.append(r);L.append(z);C.append(c)
    np.savez(f'ax/{l}{i}.npz',R=V,Z=L,C=C)
if __name__=='__main__':
    with Pool(3) as pl:pl.map(acquire,[(l,i) for l in range(2) for i in range(2)])
