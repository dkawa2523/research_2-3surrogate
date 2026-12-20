"""A second test under identical 256-byte precision allocation. b=None when blind."""
import numpy as np
def coded(T,k,b,idx):
    """One record. Common factor 1024 keeps small residuals away from half underflow."""
    anchors=T[idx,:2].astype('<f4'); rest=np.delete(np.arange(48),idx)
    def pack(t):return (1024*t).astype('<f2')
    if k=='levelB':
        m=T[rest,:2].astype('<f2')
    else:
        y=np.interp(rest,idx,anchors[:,0])
        md=pack(T[rest,0]-y)
        mhat=y+md.astype(float)/1024
        if k.startswith('resR'):z=np.interp(-mhat,-anchors[:,0],anchors[:,1])
        else:z=np.interp(rest,idx,anchors[:,1])
        ud=pack(T[rest,1]-z)
        m=np.column_stack([md,ud])
    data=anchors.tobytes()+m.tobytes()
    assert len(data)==256
    return data
def decoded(data,k,b,idx):
    rest=np.delete(np.arange(48),idx)
    T=np.empty((48,2));T[idx]=np.frombuffer(data[:128],dtype='<f4').reshape(-1,2)
    D=np.frombuffer(data[128:],dtype='<f2').astype(float).reshape(-1,2)
    if k=='levelB':T[rest]=D
    else:
        T[rest,0]=np.interp(rest,idx,T[idx,0])+D[:,0]/1024
        if k.startswith('resR'):z=np.interp(-T[rest,0],-T[idx,0],T[idx,1])
        else:z=np.interp(rest,idx,T[idx,1])
        T[rest,1]=z+D[:,1]/1024
    return T[:,0],T[:,1]
