from fig14 import *
from demo14 import save_model,geometry,predict
from scipy.fft import idctn
def main():
    key=keysother()[0];Y=source(key,'hidden')
    integrated14.size2=cfg
    integrals.cache_clear()
    G=direct_integrated(model(key,True),[40])[caps[-1]][0,::2]
    h=source_fields()[1];b=20
    W=geometry(*cfg);z=predict(save_model(Y),b,h,W)
    y=idctn((G*dctn(h,norm='ortho').ravel()).reshape(z.shape),axes=(-2,-1),norm='ortho')
    print('example',key,norm(z-y)/norm(y)*100,np.max(abs(z-y))/y.max()*100)
    f,axs=charts(3,2.92)
    e=(z-y)/y.max()*100
    for j,(ax,title,v) in enumerate(zip(axs,['A    参照温度','B    2Dからの予測','C    予測 − 参照  (%)'],[y[b],z[b],e[b]])):
        ax.set_title(title,fontsize=12);ax.grid(False);ax.axis('off')
        lim=abs(e[b]).max()
        m=ax.imshow(v.T,origin='lower',extent=[0,cfg[2],0,cfg[3]],cmap=('inferno' if j<2 else 'RdBu_r'),vmin=0 if j<2 else -lim,vmax=y.max() if j<2 else lim,interpolation='nearest')
        bar=f.colorbar(m,ax=ax,orientation='horizontal',fraction=.08,pad=.05,aspect=20)
        bar.ax.tick_params(labelsize=9)
    save(f,'field')
if __name__=='__main__':main()
