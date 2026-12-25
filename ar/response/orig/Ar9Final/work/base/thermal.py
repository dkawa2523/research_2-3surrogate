import numpy as np
def loss(n,b):
    s=np.clip((n-1.98)/1.95,0.,1.)
    return .07+.04*n/(n+3)+b*(s*s*(3-2*s))
def heatlaw(b):
    def fun(y,order=0):
        n=np.exp(y)
        s=np.clip((n-1.98)/1.95,0.,1.)
        if order==0: return 1-loss(n,b)
        if order==1: return -.12*n/(n+3)**2-b*6*s*(1-s)*n/1.95
        if order==2: return -.12*n*(3-n)/(n+3)**3-b*(6*s*(1-s)*n/1.95+6*(1-2*s)*(n/1.95)**2*((s>0)&(s<1)))
        raise ValueError(order)
    fun.strength=b
    return fun
