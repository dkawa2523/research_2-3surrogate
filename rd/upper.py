"""Exact absolute minimax and certified relative brackets for a matched uniform source."""
from score import *
from scipy.optimize import brentq
def box_center(l,h):
    def center(r):return np.maximum(l,(1-r*r)*(h+l)/2.)
    def fun(r):
        z=center(r)
        return np.maximum((z-h)**2-(r*h)**2,(z-l)**2-(r*l)**2).sum()
    if norm(h-l)<1.e-10:return 0.,l
    r=brentq(fun,0.,1.,xtol=1.e-14)
    return r,center(r)
def main():
    check();pairs=np.load('data/pairs.npy');data=pd.read_csv('data/pre.csv')
    results=[]
    for r in data.query('kind=="two"').itertuples():
        a,b=[unpack(x) for x in pairs[r.pair]]
        u=solve(a,L[:1])[:,0]
        h=column(a[0],u,r.depth);l=column(b[0],u,r.depth)
        ub,z=box_center(l,h)
        assert ub>=r.predicted-1.e-12
        assert norm(z-h)<=ub*norm(h)+1.e-10 and norm(z-l)<=ub*norm(l)+1.e-10
        results.append([r.seed,r.d,r.depth,r.predicted,ub,ub-r.predicted])
    z=pd.DataFrame(results,columns='seed d depth lb ub gap'.split())
    z.to_csv('data/cert.csv',index=False)
    print(z.groupby(['d','depth'])[['lb','ub','gap']].median()*100)
    print('max gap',z.gap.max()*100)
if __name__=='__main__':main()
