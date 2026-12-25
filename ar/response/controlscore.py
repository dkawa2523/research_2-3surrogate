from fresh import *
import json
a=inputs();M=np.stack([np.load(ROOT/f'ref/M{i+70}.npz')['x'][0] for i in range(16)])
Y=pd.read_csv('results/newtruth.csv');rows=[]
for k in ['free','fixed']:
    z=np.load(ROOT/f'models/control_{k}.npz');ix=[[tuple(t) for t in row] for row in json.loads(str(z['terms']))]
    if k=='free':
        assert [r[len(p):] for r,p in zip(ix,low)]==[[high[m][i] for i in line] for m,line in enumerate(np.load(ROOT/'models/tailstate.npz')['ids'])]
    tic=time.process_time();X=taylor(a,3)+vec(np.split(z['C'],np.cumsum(list(map(len,ix)))[:-1]),phi(a,ix),modes(grid()))
    N=np.exp(X[:,0]);read_n(N);cpu=z['stats'][-1,2]+time.process_time()-tic+float(bank()['cpu'])
    u,v,h,eta,d=detail(N)
    rows.append([k,1264,cpu,abs(h-Y.VH).mean(),.5*(abs(u-Y.Vhalf)+abs(v-Y.Vfull)).mean(),100*(norm3(N-M)/norm3(M)).mean(),abs(h-Y.MH).mean(),z['stats'][-1,3]])
D=pd.DataFrame(rows,columns='control calls cpu H_err C_err n M_err prev_R'.split())
D.to_csv('results/controls.csv',index=False);print(D)
