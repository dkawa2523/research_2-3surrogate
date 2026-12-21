"""Separate current profile from sheet height within each original quartet.
First geometry only, all 4 x 4 drive/height combinations with repeated heights
kept with their original multiplicity. Read the existing 4 matched rows.
"""
from factor21 import cases,context,cached,entry,Pool,pd
if __name__=='__main__':
    old=pd.read_csv('factor21.csv')
    args=[]
    rows=[]
    for c in range(4,28):
        ids=[i for i in cases if context(i)==c]
        h=ids[0]
        for j in ids:
            for k in ids:
                if j==k:
                    r=old.query('material==@c & part==@h & drive==@j').iloc[0].to_dict()
                    r.update(height_index=k,b=cached(k)[1]); rows.append(r)
                else:
                    args.append((c,h,j,k))
    with Pool(3) as pool:
        rows.extend(pool.map(entry,args,chunksize=2))
    d=pd.DataFrame(rows).sort_values(['material','drive','height_index'])
    for k in ('fine','fast'):
        d[k]=d[k+'_te']-d[k+'_tm']
    for key in ('material','part','drive','panel','height_index','b'):
        d[key]=d[key].astype('int')
    d.to_csv('factor21_height.csv',index=False)
    print('maxres',d.res.max())
