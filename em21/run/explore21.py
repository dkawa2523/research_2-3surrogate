from design import *
from observe21 import recover21
def trial(i):
    J,b,tags=inputs(i); c=context(i)
    tm=data(A,c,'tm')
    w=recover21(A['tm3'][c]);p=w[0]
    Y=plane(J,layer(b,p));S=inflate(tags,w)
    P=power(Y,S);P0=power(Y,np.broadcast_to(p,S.shape))
    q=norm(power(Y,inflate(tags,tm)-S))/norm(P0)
    rho=norm((S[:2]-p)*Y/np.sqrt(S[:2]))/norm(np.sqrt(p)*Y)
    a=norm(P-P0)/norm(P0)
    t=norm(power(Y,np.broadcast_to(p,S.shape)*abs(S-p)/np.sqrt(S*p)))/norm(P0)
    z=(S[:2]-p)*Y
    return dict(i=i,rho=rho,delta=q,D=a,s=t,r=q/rho,r2=q/t,r3=q/a,
       global0=norm(tm[0,1:]/p[1:]-1)/np.sqrt(23),b=b)
if __name__=='__main__':
    x=pd.DataFrame([trial(i) for i in cases]).set_index('i')
    d=pd.read_csv('diagnosis21.csv');m=d.pivot(index='i',columns='obs',values='ref')
    x['te']=m.te;x['tm']=m.tm;x['ax']=m.teH;x['gap']=m.tm/m.te
    x['num']=d.query('obs=="true"').set_index('i').num
    print(x.describe().round(4).T)
    print(x.corr('spearman').loc[:,['te','tm','ax','gap','num']].round(3))
    for y in ('r','r2','r3'):
        print(x[[y,'gap']].quantile([.25,.5,.75,.9]))
    print(x[['rho','delta','r','r2','te','tm','num']].iloc[40:44])
