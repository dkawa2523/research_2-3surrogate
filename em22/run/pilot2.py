from pilot22 import *
def test(i):
    c=2000+i//4;inp=layout22(i);J,b,lab=inp
    xt,xz=[capture(physical(c,72),tm,3) for tm in [False,True]]
    w=sample(physical(c));S=medium(lab,w)
    E,_=ref(Green(g,w[0],w[3]),J,b,S)
    y=g.power(E,S)
    q=sample(decode(xt,xz));S=medium(lab,q)
    rows=[]
    for kind in ['J2','E']:
        for base in ['1.25','1.75','2.0','2.5','3.0','4.0','5.0','6.0','8.0','harm','mid','host','avg']:
            if base[0].isnumeric():L=Layer(np.full(d,float(base)),np.full(d,2.5))
            elif base=='harm':L=Layer(*[2/(1/a.max(0)+1/a.min(0)) for a in [q[:3],q[3:]]])
            else:L=choose(q,base)
            for m in [3,4,5,6]:
                h=solve22(S,L,J,b,kind,m)
                rows.append([i,kind,base,m,100*norm(h-y)/norm(y)])
    return rows
if __name__=='__main__':
    with Pool(4) as p:d0=pd.DataFrame(sum(p.map(test,range(16)),[]),columns='i k base m P'.split())
    d0.to_csv('pilot2.csv',index=False)
    print(d0.groupby(['k','base','m']).P.mean().unstack().round(4))
