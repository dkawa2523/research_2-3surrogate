from lab import *
from precision import point
groups=[(27.,2.8,.36,46.,1.75),(30.,3.4,.25,47.75,3.75),(32.,3.2,.39,45.25,1.75),(35.,2.6,.28,48.75,3.75)]
pts=np.array([[i,h,P,a,D,s] for h,P,a,D,S in groups for s in (0.,S) for i in Iset])
if __name__=='__main__':
    if sys.argv[1]=='plan':pd.DataFrame(pts,columns='I H P a D S'.split()).to_csv('../data/held.csv',index=False)
    else:
        begin()
        jobs=[(j,x)for j,x in enumerate(pts)]
        for j,(i,h,P,a,D,S) in jobs:
            point(f'c{j:02d}','M',i,(h,P,a,D),S)
