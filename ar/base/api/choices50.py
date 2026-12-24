from setup50 import *
variant(1.,.84,.32) #24
devices.append(make((36,55,74),40,28,40,86,14,(21,156)))
js=[2,3,4]
ks=[13,15,16,17,18,19,20,21,22,23,24]
assert refb.geo==devices and len(devices)==5
def rescue(k):
    setup(k)
    tic=process_time()
    a,_=exact(k,'ax')(base,.72)
    ct=process_time()-tic
    h=exact(k,'ax',False)
    run=h.__closure__[list(h.__code__.co_freevars).index('fn')].cell_contents
    start=process_time()
    for relax in [.79,.5,.3,.65,.9]:
        try:
            x,z=run(media[k][:2],base,7.5,'ax',relax=relax)
            print(k,'recovered',relax,z[:7])
            np.savez(f'design49/rec{k}.npz',a=a,h=x,ca=ct,ch=process_time()-start)
            return
        except Exception as ex:print(k,relax,str(ex)[-100:])
if __name__=='__main__':
    a=pd.read_csv('pre/axis.csv')
    for k in (15,23,24):
        if k!=24:rescue(k)
        a=a[a.k!=k].reset_index(drop=True)
        a.loc[len(a)]=observe(k)
    a.sort_values('k').to_csv('pre/used.csv',index=False)
