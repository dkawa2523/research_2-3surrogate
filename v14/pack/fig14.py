from study import *
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter
Path('figures').mkdir(exist_ok=True)
navy,teal,orange,gray,slate='#113953','#00867a','#cd5926','#8aa4b3','#556c7d'
mpl.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'font.size':11,'axes.titlesize':13,'axes.labelsize':11,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':10,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#aec1c8','axes.labelcolor':navy,'text.color':navy,'axes.titlecolor':navy,'xtick.color':slate,'ytick.color':slate,'axes.unicode_minus':False,'mathtext.fontset':'stix','legend.fontsize':10,'legend.frameon':False,'axes.grid':True,'grid.color':'#dce5e8','grid.linewidth':.6,'axes.axisbelow':True,'lines.linewidth':2.1})
def charts(n=2,height=3.55):
    return plt.subplots(1,n,figsize=(9.35,height),layout='constrained')
def save(f,name):
    f.savefig('figures/'+name+'.png',dpi=195,pad_inches=.04,bbox_inches='tight')
    plt.close(f)
from fit14 import *
from matplotlib.ticker import FuncFormatter
def bars(ax,names,values,cols,lim=None,fmt='.5f'):
    pos=np.arange(len(values))[::-1]
    ax.barh(pos,values,height=.57,color=cols)
    ax.set_yticks(pos,names);ax.set_xlim(0,lim or max(values)*1.48);ax.grid(False,axis='y')
    for i,t in enumerate(values):
        ax.text(t+ax.get_xlim()[1]*.02,pos[i],format(t,fmt)+'%',ha='left',va='center',fontsize=10.4)
    ax.set_xlabel('3D相対誤差の中央値  (%)')
def lines(ax,series,classes,ylabel):
    x=np.arange(len(classes))
    for name,y,c,l in series:ax.plot(x,y,l,c=c,label=name,ms=5.5)
    ax.set_yscale('log');ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:('%g'%v)))
    ax.set_xticks(x,classes)
    ax.set_ylabel(ylabel);ax.legend(fontsize=9.8)
def figures():
    d=pd.read_csv('data/robust.csv')
    f,axes=charts(2,3.1)
    for ax,t,title in zip(axes,['FE1','hidden'],['A    境界が観測点に一致','B    境界が観測点の途中にある']):
        g=d[d.task==t].groupby('method').error.median()*100
        vals=[g['native1'],g['localNN'],g['integralNN']]
        bars(ax,['16区間・温度','47区間・熱収支','47区間・温度'],vals,[gray,navy,teal],lim=.0127)
        ax.set_title(title)
    save(f,'result')
    f,axes=charts(2,3.38)
    d=pd.read_csv('data/summary.csv').query('model=="layer"')
    for ax,t,cl,title in zip(axes,[['cg2','cg3','cg4','cg6','cg10'],['r24z1','r48z1','r96z1','r192z4','r384z8']],[['1e−2','1e−3','1e−4','1e−6','1e−10'],['24','48','96','192¹','384²']],['A    CGを止める相対残差','B    半径方向の格子数']):
        s=[(name,d[d.method==key].set_index('input').loc[t].error.values,c,l) for name,key,c,l in [('従来7成分','old7',gray,'o-'),('前回の雑音補正','v13',orange,'s--'),('元格子・16区間','native1',teal,'^-')]]
        lines(ax,s,cl,'相対誤差の中央値  (%)');ax.set_title(title)
    save(f,'test')
    f,axes=charts(2,3.05)
    d=pd.read_csv('data/spectral.csv')
    ax=axes[0];u=d[d.method=='unpooled'].groupby('projected').spectral.median()*100
    bars(ax,['粗い格子','固有値のみ変更','セル平均'],[u.coarse,u.point,u.continuous],[gray,orange,teal],fmt='.4f')
    ax.set_title('A    同じ47区間で出力計算を変更')
    u=d[d.projected=='continuous'].groupby('method').spectral.median()*100
    bars(axes[1],['従来7成分','前回法','元格子16区間','元格子47区間'],[u.old7,u.v13,u.native1,u.unpooled],[gray,orange,navy,teal],lim=.027,fmt='.5f')
    axes[1].set_title('B    セル平均に統一し、保存方法を比較')
    save(f,'projection')
    f,axes=charts(2,3.05)
    for i,ax in enumerate(axes):
        g=pd.read_csv('data/finer.csv');z=pd.read_csv('data/new_results.csv')
        methods=[('前回法','v13',orange,'s--'),('16区間','native1',navy,'o-'),('47区間','unpooled',teal,'^-')]
        series=[]
        for name,k,c,l in methods:
            mask=(g.method==k)&(g.projected=='continuous')&(g.type==i)
            vals=[a.loc[mask,b].median()*100 for a,b in [(z,'ref8'),(z,'ref16'),(g,'ref32'),(d,'spectral')]]
            series.append((name,vals,c,l))
        lines(ax,series,['8倍','16倍','32倍','積分参照'],'相対誤差の中央値  (%)')
        ax.set_title(['A    滑らかな二つの発熱域','B    一部が欠けたリング状発熱域'][i])
    save(f,'refine')
    f,axes=charts(2,3.2)
    d=pd.read_csv('../extra/reaction14.csv')
    for i,col in enumerate(['coeff_scaled_rel','volume3d_rel']):
        series=[]
        for key,c,l in [('float16',orange,'s-'),('float32',teal,'o-')]:
            series.append((key,100*d[d.archive==key][col].values,c,l))
        lines(axes[i],series,['8','16','32','48'],'相対誤差  (%)')
        axes[i].set_title(['A    復元した物性','B    転用した3D分布'][i])
        axes[i].set_xlabel('深さ方向の節点数')
        axes[i].yaxis.set_major_formatter(mpl.ticker.LogFormatterMathtext())
    save(f,'react')
if __name__=='__main__':figures()
