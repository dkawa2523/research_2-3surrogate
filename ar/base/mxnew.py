"""Exploration follow-up: new mean geometries and new row spacings after fits have frozen."""
from mxref import solve
from mxscore import *
gp=[(27.,44.,1.5),(30.25,47.,3.5),(33.75,45.,1.5),(35.25,48.5,3.5)]
new=np.array([(i,h,q,s*f,p)for f,(h,q,s),i,p in product([0.,1.],gp,curr,[0.,90.])])
dest=Path('../newraw')
def forecast():
    from predict import predict
    q=pd.DataFrame(new,columns='I H D S phi'.split())
    for model in ['rf_keep_3x3','poly_keep_5x5','pair_raw_0x0','pair_keep_3x3']:
        q[model]=[predict(*v,model=model)['J'] for v in new]
    q.to_csv(out/'new_predictions.csv',index=False)
def calc(j):
    path=dest/f'{j}.npz'
    if path.exists():return 'cached'
    t=time.process_time();x,z=solve('M',new[j]);y=polar(x)
    np.savez(path,y=y,pt=new[j],stat=z,cpu=time.process_time()-t)
    return str(j)
def assess():
    a=pd.read_csv(out/'new_predictions.csv')
    fields=[];cost=0.
    for j,u in enumerate(new):
        q=np.load(dest/f'{j}.npz');assert np.allclose(q['pt'],u)and max(q['stat'][1:6])<2e-7 and q['stat'][7]<2e-8
        fields.append(q['y'][0]);cost+=float(q['cpu'])
    Y=np.stack(fields);t=(spec(Y)*np.exp(-1j*np.deg2rad(new[:,4]))).real/Y.mean(-1)
    a['M']=t
    def diff(y):return y[64:]-y[:64]
    def deltai(y):
        w=findroots(y)
        return np.array([b[0]-a[0]if len(a)==len(b)==1 else np.nan for a,b in zip(w[:8],w[8:])])
    v=deltai(t);r=pd.DataFrame(dict(H=np.repeat(np.array(gp)[:,0],2),phase=[0,90]*4,M=v))
    rows=[]
    for col in list(a.columns[5:-1])+['zero']:
        y=np.r_[t[:64],t[:64]] if col=='zero' else a[col].values
        u=deltai(y);r[col]=u
        rows.append([col,np.nanmean(abs(u-v)),sum(np.isfinite(u-v)),sum(u*v>0),np.mean(abs(diff(y)-diff(t))),sum(diff(y)*diff(t)>0)])
    d1=pd.DataFrame(rows,columns='model shift_error matches sign8 Jshift_error Jsign64'.split())
    a.to_csv(out/'new_validation.csv',index=False);d1.to_csv(out/'new_scores.csv',index=False);r.to_csv(out/'new_shifts.csv',index=False)
    print('extra CPU',cost);print(d1);print(r.to_string(index=False))
if __name__=='__main__':
    if sys.argv[1]=='solve':batch(calc,list(range(len(new))),int(sys.argv[2]))
    elif sys.argv[1]=='predict':
        sys.path.insert(0,'..')
        forecast()
    else:assess()
