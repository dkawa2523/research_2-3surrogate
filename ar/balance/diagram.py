from six import *
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#80a1ae','text.color':'#163849','axes.labelcolor':'#163849','xtick.color':'#345567','ytick.color':'#345567','axes.unicode_minus':False})
navy='#173e55';green='#007c70';red='#c14c22'
def save(f,n):
    f.savefig(here/(n+'.png'),dpi=205,bbox_inches='tight',pad_inches=.1,facecolor='white');plt.close(f)
def field():
    z=np.load(here/'volume.npz');p=z['pts'];x=z['X'];q=p[(p[:,6]==63)&(p[:,0]==11.5)&(p[:,5]>0)][0,:6]
    def get(ph):
        return np.exp(x[(p[:,6]==ph)&(p[:,0]==11.5)&(p[:,5]>0),0])[0]*1e17
    # horizontal slice, first interior cell
    def bias(n):
        a=n[0];return 100*(a/a.mean(-1,keepdims=True)-1)
    v=[bias(get(45)),bias(get(63)),bias(forecast6([q],63)['ne_m3'][0])]
    f,ax=plt.subplots(1,3,figsize=(9.2,3.25),subplot_kw={'projection':'polar'},layout='constrained')
    mx=np.ceil(10*np.max(np.abs(v)))/10
    cm=LinearSegmentedColormap.from_list('t',[navy,'#74acbe','#f8f8f5','#eda26f','#a73215'])
    for a,t,s in zip(ax,v,['45°  学習位相の参照','63°  未学習位相の参照','63°  45°モデルから予測']):
        a.grid(False);a.set_xticks([]);a.set_yticks([])
        u=a.pcolormesh(np.linspace(0,2*np.pi,33),np.arange(19),t,cmap=cm,vmin=-mx,vmax=mx)
        a.spines['polar'].set_linewidth(.5);a.set_title(s,pad=9,fontsize=12,color=navy,fontweight='bold')
    c=f.colorbar(u,ax=ax,orientation='horizontal',pad=.07,shrink=.62,aspect=40,ticks=[-mx,-mx*.5,0,mx*.5,mx])
    c.ax.tick_params(labelsize=10)
    save(f,'field')
def curves():
    f,ax=plt.subplots(1,2,figsize=(9.2,3.35),layout='constrained')
    for a,ph in zip(ax,[21,63]):
        a.set_title('空間位相 '+str(ph)+'°   /   二列',loc='left',fontsize=12,pad=8,fontweight='bold');a.set_axisbelow(True);a.grid(alpha=.43,color='#b5c9d1',lw=.65)
        for key,c,m,t in [('fresh',navy,'o','3D参照'),('locked',red,'s','45°からの予測')]:
            u=pd.read_csv(here/(key+'.csv'));u=u[(u.S>0)&(u.phi==ph)]
            a.plot(u.I,u.J*1e3,'-',marker=m,color=c,markerfacecolor='white',lw=1.6,ms=4,label=t)
        a.axhline(0,lw=.9,color=green);a.set_xlabel('電流 [A]');a.set_ylabel('反転指標 J × 10³');a.set_xticks([7.5,9.5,11.5,13.5,15.5]);a.legend(frameon=False,fontsize=9.4)
    save(f,'curves')
if __name__=='__main__':field();curves()
