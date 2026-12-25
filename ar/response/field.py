from fresh import *
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
p=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if p.exists():
    fontManager.addfont(str(p))
    mpl.rcParams['font.family']=FontProperties(fname=str(p)).get_name()
mpl.rcParams['axes.unicode_minus']=False
pred=np.exp(list(predict_tail(inputs(),'state'))[-1][-1]()[10:12,0])
V=np.stack([np.load(ROOT/f'ref/V{i}.npz')['x'][0] for i in (80,81)])
def hh(x):
    r=x/(x.mean(3).mean(1)@(np.arange(x.shape[2])+.5)*2/x.shape[2]**2)[:,None,None,None]
    q=200*harmonic(r,1).real
    return q[0],q[1],q[1]-2*q[0]
a,b,h=hh(V);hp=hh(pred)[-1]
fig=plt.figure(figsize=(10.3,3.15),dpi=190)
cx='#133047'
cm=mpl.colors.LinearSegmentedColormap.from_list('dif',['#026267','#90c9c3','#fafafa','#efb099','#b33e13'])
def group(x,y,p,q,x1,x2):
    m=np.ceil(max(np.max(abs(p)),np.max(abs(q)))*10)/10
    print(x,m)
    for i,(L,z) in enumerate([(x,p),(y,q)]):
        ax=fig.add_axes([x1+.227*i,.286,.197,.49])
        im=ax.imshow(z,extent=[0,150,100,0],cmap=cm,interpolation='nearest',aspect='auto',vmin=-m,vmax=m)
        ax.set(xticks=[0,75,150],yticks=[0,50,100] if i==0 else [])
        ax.set_title(L,fontsize=11.8,color=cx,pad=9)
        if i==0:ax.set_ylabel('深さ (mm)',color=cx,fontsize=10)
        ax.tick_params(axis='both',length=1.5,labelsize=9.5,colors=cx,pad=2)
        for sp in ax.spines.values():sp.set_color('#9bb2b9')
    cb=fig.colorbar(im,cax=fig.add_axes([x1+.045,.128,.33,.036]),orientation='horizontal',ticks=[-m,0,m])
    cb.ax.tick_params(length=0,labelsize=10,pad=1,colors=cx);cb.outline.set_visible(False)
group('細格子　半振幅','細格子　全振幅',a,b,.067,0)
group('非線形成分　細格子','非線形成分　予測',h,hp,.562,0)
fig.savefig('field.png')
