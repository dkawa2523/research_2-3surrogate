from model import *

def div(F):
    return sum(F.shape[1]*np.diff(u,axis=i)[tuple(slice(1,None) if j!=i else slice(None) for j in range(3))] for i,u in enumerate(F))
