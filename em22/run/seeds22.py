from data22 import *
def base22(q,key):
    if key=='harm':return Layer(*[2/(1/a.max(0)+1/a.min(0)) for a in [q[:3],q[3:]]])
    return choose(q,key)
def run22(inp,q,k,base,m):
    J,b,lab=inp
    S=medium(lab,q);L=base22(q,base)
    if not k.endswith('+'):return solve22(S,L,J,b,k,m)
    k=k[:-1]
    B=L.B;U=L.source(J,b)
    if k=='E':
        rhs=np.zeros_like(S,dtype=complex);rhs[:2]=U
        Z=S-B
        f=lambda y:L.G(Z*y)
        e=rhs-krylov(lambda y:y+f(y),f(rhs),m)
        return g.power(e,S)
    inv=1/S;delta=1/B-inv
    u=B[:2]*U
    if k=='J2':
        f=lambda y:L.H(fold(delta*lift(y)))
        j=lift(u+krylov(lambda y:y-f(y),f(u),m))
    else:
        a=np.zeros_like(S,dtype=complex);a[:2]=u
        if k=='J3':f=lambda y:L.H(delta*y)
        elif k=='Jlift':f=lambda y:lift(L.H(fold(delta*y)))
        else:raise KeyError(k)
        j=a+krylov(lambda y:y-f(y),f(a),m)
    return g.power(j,inv)
