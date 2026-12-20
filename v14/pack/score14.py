from freeze14 import *
from fixed import decoder
from study import q64,compile_op,read
from targets13 import targets
def reference(mat,section,l,b):
    return direct(*mat,l,b) if section=='nodal' else fe(*mat,l,b,scheme='exact')
def reconstruct(blob,b,element):
    if not element:return decoder(blob,b)
    x=read(blob)
    return compile_op(fe(x[:48],edge@x[48:],q64,b))
def job(task):
    key,b,records=task
    layer=key[0]=='layer'
    mat=mat14(*key)
    refs=[reference(mat,key[0],l,b) for l,_,_ in targets()]
    dns=[]
    for r,(_,f,_) in zip(refs,targets()):
        den=np.sum((f*r)**2,axis=0);dns.append((den.sum(),den[1:].sum()))
    memo={};out=[]
    for row,idx,name,blob in records:
        useFE=layer and name in ('native1','native7')
        keyrec=(useFE,blob)
        if keyrec not in memo:
            U,w=reconstruct(blob,b,useFE)
            es=[];cs=[]
            for r,(_,f,S),(dn,dc) in zip(refs,targets(),dns):
                de=np.sum(((U@(w@S)-r)*f)**2,axis=0)
                es.append(np.sqrt(de.sum()/dn));cs.append(np.sqrt(de[1:].sum()/dc))
            memo[keyrec]=es+cs
        out.append([row,idx,name,b,*memo[keyrec]])
    return out
ecols=['e'+str(i) for i in range(7)]
ccols=['c'+str(i) for i in range(7)]
def readrecords():
    d=pd.read_csv('data/index.csv').merge(pd.read_csv('data/keys.csv'),on='idx')
    assert d.valid.all()
    a=Path('data/frozen.bin').read_bytes()
    assert len(a)==256*len(d)
    d['blob']=[a[x*256:(x+1)*256] for x in d.slot]
    return d
def main():
    check()
    d=readrecords()
    jobs=[]
    for key,g in d.groupby(['section','family','seed']):
        for b in depths:
            records=list(g.loc[(g.b==-1)|(g.b==b),['slot','idx','method','blob']].itertuples(name=None,index=False))
            jobs.append((key,b,records))
    targets()
    vals=[]
    with Pool(5) as pool:
        for i,x in enumerate(pool.imap(job,jobs,chunksize=2)):
            vals+=x
            if i%100==0:print(i,len(jobs),flush=True)
    d=pd.DataFrame(vals,columns=['slot','idx','method','b']+ecols+ccols)
    assert len(d)==920*9*12
    d.to_csv('data/out.csv.gz',float_format='%.12g',compression={'method':'gzip','compresslevel':4},index=False)
    print('scored',len(d)*7,flush=True)
if __name__=='__main__':main()
