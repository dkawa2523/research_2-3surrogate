from fit14 import *
def main():
    S=weights((32,26,1.8,1.36),4);q=domain(1)[1].reshape(2,-1)
    l,M=grid((32,26,1.8,1.36),4)
    out=[]
    for key in holdkeys():
        mat=mat14(*key)
        codes=[(t,tempfit(y)) for t,y in examples(key)]
        for b in bb:
            H=(M@fe(*mat,l,b,scheme='exact').T).T
            for t,buf in codes:
                U,w=analytic(buf,b);pred=U@(w@S)
                for j,f in enumerate(q):
                    out.append([t,key[1],key[2],b,j,norm((H-pred)*f)/norm(H*f)])
    z=pd.DataFrame(out,columns='mode family seed b type error'.split())
    z.to_csv('data/integral_cg.csv',index=False)
    print(z.groupby('mode').error.median()*100)
if __name__=='__main__':main()
