from fresh import *
if __name__=='__main__':
    jobs=pd.read_csv(tgt/'locked.csv').values[:18].copy()
    jobs[:,6]=45
    with mp.get_context('fork').Pool(4)as pool:
        out=pd.DataFrame(pool.map(validate,jobs.tolist(),chunksize=1),columns='I H P a D S phi K J imag it residual fullres cpu'.split())
    out.to_csv(tgt/'audit.csv',index=False)
