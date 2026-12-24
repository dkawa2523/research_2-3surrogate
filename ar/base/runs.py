from lab import *
if __name__=='__main__':
    k=sys.argv[1]
    if k=='axis':
        tic=clock();begin();em,fn=rs.setup(G,0.,True)
        rows=[];st=[]
        for i,h,P,a,D,S in axis:
            update(P,a,fn);(x,y),z=fn(media,coil(h),i,'53',tol=1e-10)
            assert max(z[1:6])<2e-7 and z[7]<2e-8
            rows.append(x[...,0]);st.append(z)
            print(i,h,P,a,x[0].max(),z[1:6],flush=True)
        np.savez(d/'nine.npz',pts=axis,X=rows,st=st,cpu=clock()-tic)
    else:
        begin()
        batch(job,[(k,j,pt)for j,pt in enumerate(queries)],int(sys.argv[2]))
