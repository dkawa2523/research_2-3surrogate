"""Fresh 64. Use python audit22.py then python audit22.py score. All costs in ms."""
from plan22 import *
from make import physical,capture
import gc
fresh=range(8000,8064)
settings=[(k,b,m,'both') for k,b,ms in [
    ('E','flat',range(4,10)),('E','harm',range(4,10)),('E+','flat',range(4,8)),('E+','harm',range(4,8)),
    ('J2','harm',range(5,12)),('J2+','harm',range(4,10)),('J3','harm',[6,7,8]),('J3+','harm',[6,7,8])
    ] for m in ms]
def cindex(i):return 4000+(i-8000)//4
def data(i):return layout22(i,int(i>=8032)),recs[cindex(i)]
def predict():
    gc.disable()
    rng=np.random.default_rng(122674);rows=[]
    order=settings.copy()
    for cfg in order:output(*data(8000),cfg)
    for rep in range(3):
        for i in rng.permutation(list(fresh)):
            inp,rec=data(i)
            rng.shuffle(order)
            for cfg in order:
                t=perf_counter_ns();v=output(inp,rec,cfg)
                dt=(perf_counter_ns()-t)/1e6
                rows.append([i,*cfg,rep,dt,stamp(v)])
        print('clock',rep,flush=True)
    a=pd.DataFrame(rows,columns=cols+['rep','ms','stamp'])
    assert a.groupby(cols).stamp.nunique().max()==1
    a.to_csv('audit_clock.csv',index=False)
    freeze('audit.sha','audit22.py audit_clock.csv audit.md plan22.py make.py slab22.py seeds22.py data22.py local22.py modal22.cpp'.split())
def assess(i):
    inp,rec=data(i);J,b,lab=inp
    pred=[output(inp,rec,cfg) for cfg in settings]
    for cfg,y in zip(settings,pred):assert stamp(y)==sig[i,*cfg]
    w=sample(physical(cindex(i)));S=medium(lab,w)
    E,r=ref(Green(g,w[0],w[3]),J,b,S,1e-11);P=g.power(E,S)
    return [[i,*cfg,norm(y-P)/norm(P),r] for cfg,y in zip(settings,pred)]
if __name__=='__main__':
    recs={c:[capture(physical(c,72),tm,3) for tm in (False,True)] for c in range(4000,4016)}
    if 'score' not in sys.argv:predict()
    else:
        check('audit.sha')
        sig=pd.read_csv('audit_clock.csv').drop_duplicates(cols).set_index(cols).stamp.to_dict()
        with Pool(5) as pp:rows=sum(pp.map(assess,fresh),[])
        a=pd.DataFrame(rows,columns=cols+['err','res'])
        a.to_csv('audit_score.csv',index=False)
        print('scored',len(a),a.res.max())
