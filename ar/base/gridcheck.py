from truth import *
import time
chosen=[(0,0),(0,5),(45,3),(45,7),(90,0),(90,7)]
def run():
    start()
    for phi,c in chosen:
        for t1 in (0,1):
            pt=raw/f'r{phi}_{2*c+t1}.npz'
            while not pt.exists():time.sleep(3)
            z=np.load(pt);u=float(z['refined'])
            if not np.isfinite(u):continue
            p=z['points'][0].copy();tic=clock();j=[];I=[]
            for h in (-.18,.18):
                p[0]=u+h;I.append(p[0]);j.append(solve(p,phi,'H')[0])
            nc,x=roots(np.array(I),np.real(j));assert nc==1
            np.savez(raw/f'g{phi}_{2*c+t1}.npz',J=j,I=I,x=x,u=u,cpu=clock()-tic)
            print(phi,c,t1,u,x,clock()-tic,flush=True)
if __name__=='__main__':run()
