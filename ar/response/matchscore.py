from matched import calc
from fresh import *
rows=[];each=[]
for tag,A,Y,lo in [('new',inputs(),pd.read_csv('results/newtruth.csv'),70),('main',A0()[:32],pd.read_csv('results/rays.csv').iloc[:16],0)]:
 n=np.stack([np.load(ROOT/f'ref/M{i+lo}.npz')['x'][0] for i in range(len(A))])
 ii=(Y.Meta>20)&(Y.Veta>20)
 for i,calls,cpu,N in calc(A):
    u,v,h,eta,d=detail(N)
    hits=(u*v*Y.Vhalf*Y.Vfull>0)
    rows.append([tag,i,calls,cpu,np.mean(abs(h-Y.VH)),.5*(abs(u-Y.Vhalf)+abs(v-Y.Vfull)).mean(),100*(norm3(N-n)/norm3(n)).mean(),np.mean(abs(h-Y.MH)),abs(h-Y.VH)[ii].mean(),hits.sum()])
    for j,r in enumerate(h):each.append([tag,i,j,u[j],v[j],h[j],abs(h[j]-Y.VH[j])])
Z=pd.DataFrame(rows,columns='set step calls cpu H_err C_err n M_err strong hits'.split())
print(Z.round(6).to_string(index=False));Z.to_csv('results/matched.csv',index=False)
pd.DataFrame(each,columns='set step ray half full H errH'.split()).to_csv('results/matched_rays.csv',index=False)
