from truth import *
def check(i):
    f=np.load(raw/f'new{i}.npz');x=float(f['root'])
    theta=[x-.05,x+.05] if np.isfinite(x) else [15,45,75]
    j=[];tic=clock()
    for ph0 in theta:
        y,z,v=solve(f['I'],ph0);j.append(y)
    if np.isfinite(x):assert j[0].real*j[1].real<0
    else:assert np.all(np.sign(np.real(j))==np.sign(f['J'][0].real))
    np.savez(raw/f'bracket{i}.npz',angle=theta,J=j,cpu=clock()-tic)
    return i,np.real(j)
if __name__=='__main__':
    start();batch(check,list(range(6)),5)
