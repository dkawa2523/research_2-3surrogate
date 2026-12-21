from make import *
D=dict(np.load('records.npz'))
for k in D:
    E=[]
    for c,x in enumerate(D[k]):
        p=profile(x,k.startswith('tm'));w=physical(c)
        err=abs(p/w-1);err[:3,0]=0
        E.append(err)
    z=np.stack(E)
    print(k,'MAE',z.mean((0,2)),'p99,max',np.quantile(z[:,:3],[.99,1]))
