"""Time common design and simple root retrieval. File export and plotting excluded."""
from design9 import *
def getroot(j):
    j=j.reshape(-1,9)
    idx,b=np.where(j[:,1:]*j[:,:-1]<0)
    q=Iset[b]-j[idx,b]/(j[idx,b+1]-j[idx,b])
    v=np.full(len(j),np.nan)
    v[idx]=q
    delta=v[1::2]-v[::2]
    return v,delta
a=[]
for i in range(7):
    t=clock()
    pts,C=design()
    q=makequery(Iset)
    a.append(clock()-t)
    assert np.allclose(pts,np.load(d/'design.npz')['t'])
b=[]
for i in range(7):
    j=np.tile(Iset-11.8,32)
    t=clock()
    for l in range(1024):v,w=getroot(j)
    b.append((clock()-t)/1024)
np.savetxt(d/'charge.csv',np.c_[a,b],header='design,roots',delimiter=',',comments='')
print(a,b,np.median(a),np.median(b))
