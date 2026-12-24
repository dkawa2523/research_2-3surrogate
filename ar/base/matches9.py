from precision import *
if __name__=='__main__':
    begin();k=pd.read_csv('../scores/matches.csv')
    k['J']=[point('m'+str(j),'M',x.I,(x.H,x.P,x.a,x.D),x.S) for j,x in enumerate(k.itertuples())]
    print(k)
    k.to_csv('../scores/check.csv',index=False)
