"""Create only archived axisymmetric fields; do not construct the 3D references here."""
from study import material_case,archive,np
import pandas as pd
from pathlib import Path
depthlist=np.arange(2,47,4)
levels=[0.,.00001,.00003,.0001,.0003,.001,.003]
def material(seed,family):
    return material_case(seed,family)
def create():
    arr=[];records=[]
    for group,n,start in [('main',20,5201),('stress',8,6201)]:
        for family,s0 in [('irreg',start),('unseen',start+100)]:
            for seed in range(s0,s0+n):
                mat=material(seed,family)
                clean=archive(seed,0.,'white',profile='outer',mat=mat)[0]
                for mode in (['smooth','white'] if group=='main' else ['different','hidden']):
                    for e in (levels if group=='main' else [.0001,.001]):
                        if mode=='white' and e==0:continue
                        if mode in ['smooth','white']:
                            Y=archive(seed,e,mode,profile='outer',mat=mat)[0]
                        else:
                            from heat import cyl,gaussian_filter,norm
                            if mode=='different':
                                d=gaussian_filter(np.random.default_rng(seed+525).standard_normal(clean.shape),(.8,2.))
                            else:
                                # exactly observationally equivalent to a different uniform material scaling
                                d=clean
                            s=cyl()[3];Y=clean+e*d*norm(clean*s)/norm(d*s)
                        records.append([len(arr),group,family,seed,mode,e]);arr.append(Y)
    Path('data').mkdir(exist_ok=True)
    pd.DataFrame(records,columns='row group family seed mode noise'.split()).to_csv('data/key.csv',index=False)
    np.save('data/inputs.npy',np.array(arr))
    print('2D records',len(arr))
if __name__=='__main__':create()
