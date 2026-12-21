import choices21 as cc
from choices21 import *
from eval21 import exact
from make import physical
def one(i):
    inp=layouts(i);J,b,L=inp;c=mat(i)
    P,r=exact(spatial.current(N,J,b),physical(c+500),L)
    rows=[]
    for noise in runs(i):
        rec=item(i,noise)
        for k,n in plans(noise):
            h=solution(inp,recon(rec,k),n)
            assert stamp(h)==sig[(i,noise,k,n)]
            rows.append(dict(i=i,c=c,k=k,n=n,noise=noise,err=norm(h-P)/norm(P),res=r['res']))
    return rows
if __name__=='__main__':
    check('pre21.sha');check('choices21.sha')
    cc.book2=dict(np.load('bank21.npz'))
    sig=pd.read_csv('choice_pre21.csv').set_index(['i','noise','k','n']).stamp.to_dict()
    with Pool(5) as pp:d=pd.DataFrame(sum(pp.map(one,test_ids),[]))
    d.to_csv('choice_out21.csv',index=False)
    print('ref res',d.res.max())
    print(d.groupby(['k','n','noise']).err.mean().unstack()*100)
