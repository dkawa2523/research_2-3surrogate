"""Exact passive example and independent finite-contrast checks. Run as python duality.py."""
import sympy as sp
import numpy as np

def exact():
    # f has zero axial component. The calibration K0 has no transverse–axial coupling.
    i = sp.I
    s = sp.Symbol("s", positive=True)
    K = sp.Matrix([[3, 0, 2], [0, 5, 4], [2, 4, 6]])
    K0 = sp.diag(3, 5, 6)
    S = sp.diag(1, 1, s)
    f = sp.Matrix([17, -13+i, 0])
    assert K.is_positive_definite and K.det() == 22
    assert ((S-i*K0).inv()*f).diff(s) == sp.zeros(3,1)
    E = sp.simplify((S-i*K).inv()*f)
    ez = (-5+3*i)/((7+4*i)*s+14-8*i)
    assert sp.simplify(E[2]-ez) == 0
    p = S*sp.Matrix([u*sp.conjugate(u) for u in E])/2
    d = 65*s*s+132*s+260
    delta = sp.Matrix([9061,-5100,-1105])*(s-1)*(s-4)/(457*d)
    assert sp.simplify(p-p.subs(s,1)-delta) == sp.zeros(3,1)
    assert sp.simplify(p-p.subs(s,4/s)) == sp.zeros(3,1)
    assert sp.simplify(p[2]-17*s/d) == 0
    assert sp.simplify(p.diff(s).subs(s,2)) == sp.zeros(3,1)
    assert sp.simplify((s*sp.diff(sp.log(ez*sp.conjugate(ez))/2,s)).subs(s,2)) == -sp.Rational(1,2)
    a,b = sp.simplify(ez.subs(s,1)),sp.simplify(ez.subs(s,4))
    r = sp.simplify(abs(a-b)/(abs(a)+abs(b)))
    assert sp.simplify(r-sp.sqrt(29705)/457)==0
    # Two spatially independent copies with identical excitation and swapped profiles.
    r2 = sp.simplify(sp.sqrt(2)*abs(a-b)/(2*sp.sqrt(abs(a)**2+abs(b)**2)))
    print("Ez minimax for s=1 or 4:",r,float(r))
    print("Ez minimax for two blocks (1,4) or (4,1):",r2,float(r2))
    print("p(1)=p(4):",sp.simplify(p.subs(s,1)).T)
    print("p(2):",sp.simplify(p.subs(s,2)).T)

def finite():
    rng = np.random.default_rng(31507)
    rows = []
    for _ in range(100):
        n=12
        B=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        K=B@B.conj().T/n
        s,t=np.exp(rng.uniform(0,np.log(10),(2,n)))
        f=rng.normal(size=n)+1j*rng.normal(size=n)
        f[n//2:]=0
        x=np.linalg.solve(np.diag(s)-1j*K,f)
        y=np.linalg.solve(np.diag(t)-1j*K,f)
        u,v=np.sqrt(s)*x,np.sqrt(t)*y
        m,d=(v+u)/2,v-u
        L=K/(s*t)[:,None]**.25/(s*t)[None,:]**.25
        I=np.eye(n)
        U=np.linalg.solve(I-1j*L,I+1j*L)
        a=np.log(t/s)/4
        W,H=np.cosh(a),np.sinh(a)
        heat=(t*abs(y)**2-s*abs(x)**2)/2
        norm=np.linalg.norm
        err=norm(W*d+2*U@(H*m))/norm(W*d)
        error_p=norm(heat-(m.conj()*d).real)/norm(heat)
        rows.append([err,error_p,norm(U.conj().T@U-I)])
    maxerr=np.max(rows,axis=0)
    print("100 random systems: maxima of state, heat, unitarity residuals",maxerr)
    assert maxerr.max()<1.e-11
if __name__=="__main__":
    exact()
    finite()
