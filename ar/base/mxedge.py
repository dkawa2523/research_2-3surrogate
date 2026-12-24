"""Post-hoc checks of interpolation in 8 held-out pairs and of the 8.3 A failure. No model tuning."""
from mxnew import *
import sys
sys.path.insert(0,'..')
from predict import predict
fd=Path('../diagnostics');fd.mkdir(exist_ok=True)
def basecases():
    v=pd.read_csv(out/'new_validation.csv')
    r=findroots(v.M.values)
    return [tuple([float(k[0]),*new[16*(j//2)+j%2,1:]]) for j,k in enumerate(r)]
def do(arg):
    k,g,pt=arg;file=fd/f'{g}{k}.npz'
    if file.exists():return str(file)
    t=time.process_time();x,z=solve(g,pt)
    j=obs(x[0][None],np.array([pt]))[0][0]
    np.savez(file,y=polar(x),pt=pt,status=z,J=j,cpu=time.process_time()-t)
    return str(file)
def process():
    t=pd.read_csv(out/'new_validation.csv');pts=basecases();ref=[]
    for k,p in enumerate(pts):
        v=np.load(fd/f'M{k}.npz');a=float(v['J']);i=p[0];q=t.iloc[16*(k//2)+k%2:16*(k//2+1):2]
        l=np.searchsorted(q.I,i);r=q.iloc[l]if q.iloc[l].M*a<0 else q.iloc[l-1]
        newi=i-a*(r.I-i)/(r.M-a)
        ref.append(newi)
    vals=pd.read_csv(out/'new_shifts.csv')
    vals['refined']=np.array(ref)[8:]-np.array(ref)[:8]
    edge=[]
    for j,(s,i)in enumerate(product((0.,3.5),(8.,8.3,9.1))):
        pt=(i,35.25,48.5,s,90.)
        old=t[(t.H==35.25)&(t.S==s)&(t.phi==90)&(abs(t.I-i)<1e-6)]
        a=float(np.load(fd/f'M{16+j}.npz')['J']) if i==8. else old.M.iloc[0]
        b=float(np.load(fd/f'H{16+j}.npz')['J'])
        edge.append([s,i,a,b,*[predict(*pt,model=key)['J']for key in ['pair_keep_3x3','pair_raw_0x0','poly_keep_5x5']]])
    u=pd.DataFrame(edge,columns='S I M Hgrid pair_keep_3x3 pair_raw_0x0 poly_keep_5x5'.split())
    vals.to_csv(out/'refined_shifts.csv',index=False);u.to_csv(out/'edge.csv',index=False)
    print(u);print('refinement',abs(vals.refined-vals.M).mean(),abs(vals.refined-vals.M).max())
    print('MAE',abs(vals.iloc[:,3:-1].sub(vals.refined,axis=0)).mean())
if __name__=='__main__':
    if len(sys.argv)>1:
        jobs=[(k,'M',p)for k,p in enumerate(basecases())]
        jobs+=[(16+j,g,(i,35.25,48.5,s,90.))for j,(s,i)in enumerate(product((0.,3.5),(8.,8.3,9.1)))for g in ('H','M')if i==8. or g=='H']
        batch(do,jobs,int(sys.argv[1]))
    process()
