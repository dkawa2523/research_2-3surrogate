"""Descriptive only. Prior 16 rays informed the revision and are NOT its held-out test."""
from fresh import *
def report():
    R=pd.read_csv('results/rays.csv')
    A=A0()
    N=np.stack([np.load(ROOT/f'ref/M{i}.npz')['x'][0] for i in range(40)])
    result=[]
    for k in ['H','C','state']:
        name,j,n,cpu,f=list(predict_tail(A,k))[-1];Y=np.exp(f()[:,0]);u,v,h,a,d=detail(Y)
        for i,x in R.iterrows():
            result.append([k,i,abs(h[i]-x.VH),.5*(abs(v[i]-x.Vfull)+abs(u[i]-x.Vhalf)),100*np.mean((norm3(Y-N)/norm3(N))[2*i:2*i+2]),(u[i]*v[i]<0)==x.Vflip])
    p=pd.DataFrame(result,columns='tail ray H C n right'.split())
    print(p.query('ray<16').groupby('tail').mean())
    p.to_csv(ROOT/'results/posthoc.csv',index=False)
if __name__=='__main__':report()
