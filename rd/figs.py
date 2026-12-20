from model import *
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter
Path('../figures').mkdir(exist_ok=True)
navy,teal,orange,gray,slate='#113953','#00867a','#cd5926','#8aa4b3','#556c7d'
mpl.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'font.size':11,'axes.titlesize':13,'axes.labelsize':11,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':10,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#aec1c8','axes.labelcolor':navy,'text.color':navy,'axes.titlecolor':navy,'xtick.color':slate,'ytick.color':slate,'axes.unicode_minus':False,'mathtext.fontset':'stix','legend.fontsize':10,'legend.frameon':False,'axes.grid':True,'grid.color':'#dce5e8','grid.linewidth':.6,'axes.axisbelow':True,'lines.linewidth':2.1})
def charts(n=2,height=3.55):
    return plt.subplots(1,n,figsize=(9.35,height),layout='constrained')
def save(f,name):
    f.savefig('../figures/'+name+'.png',dpi=195,pad_inches=.04,bbox_inches='tight')
    plt.close(f)
from score import unpack
d=pd.read_csv('data/pre.csv')
A,B=[unpack(t) for t in np.load('data/pairs.npy')[726]]
f,axs=charts(2,3.6)
a,b=axs
for k,M,col,ls in [('候補 A',A,navy,'-'),('候補 B',B,orange,'--')]:
    a.semilogy(np.arange(n),solve(M,L[:1])[:,0],color=col,ls=ls,label=k)
    b.plot(np.arange(n),solve(M,L[:1],31)[:,0],color=col,ls=ls,label=k)
for ax in axs:
    ax.set(xlabel='深さの番号　（表面 0 → 最深部 31）',xticks=[0,8,16,24,31],xlim=(0,31));ax.axvspan(26,31,alpha=.09,color=orange)
a.set_title('A　表面から励起したとき');b.set_title('B　最深部から励起したとき')
a.set_ylabel('面内平均の単位応答');a.legend();b.legend(loc='upper left');b.set_ylim(bottom=0)
b.annotate('内部の応答が分かれる',xy=(29,.073),xytext=(3,.092),fontsize=11,color=orange,arrowprops=dict(arrowstyle='->',color=orange))
save(f,'cause')
z=pd.read_csv('../heat/measured.csv')
f,axs=charts(2,3.2)
for ax,task,title in zip(axs,['FE1','hidden'],['A　層境界と観測面が一致','B　層境界が観測面の間にある']):
    for i,(m,c) in enumerate(zip(['KRR256','KRRfull','fit47','known'],[slate,gray,teal,navy])):
        y=100*z.query('task==@task and method==@m').error
        ax.plot([y.min(),y.max()],[3-i,3-i],c=c,lw=.8)
        ax.plot([y.quantile(.1),y.quantile(.9)],[3-i,3-i],c=c,lw=6,solid_capstyle='round')
        ax.plot(y.median(),3-i,'o',color=c,mec='white',ms=8)
    ax.set_xscale('log');ax.set(xlabel='3D 温度場の相対誤差（%）',xlim=(.00022,1.6),ylim=(-.52,3.5))
    ax.set_xticks([.001,.01,.1,1],['0.001','0.01','0.1','1'])
    ax.set_yticks(range(4),['物性既知','47 区間','回帰 3072 B','回帰 256 B'])
    ax.set_title(title)
save(f,'heat')
f,axs=charts(2,3.4)
q0=d.query('kind=="all" and depth==31')
for ix,(ax,b) in enumerate(zip(axs,[16,31])):
    for level,color in zip([8,4,1],[orange,teal,navy]):
        t=d.query('kind=="all" and depth==@b and d==@level')
        p=t.groupby('eps').predicted.quantile([.1,.5,.9]).unstack()*100
        ax.plot(p.index,p[.5],'o-',c=color,label=f'd = {level}',ms=5)
        ax.fill_between(p.index,p[.1],p[.9],color=color,alpha=.11)
    ax.axhline(1,color=gray,lw=1,ls='--');ax.set_xlabel('2D 全場の許容相対誤差 ε');ax.set(xscale='log',yscale='log',ylim=(.00001,20))
    ax.set_yticks([.0001,.001,.01,.1,1,10],['0.0001','0.001','0.01','0.1','1','10'])
    ax.set_xticks(p.index)
    ax.set_title(['A　中間面の励起','B　最深部の励起'][ix])
axs[0].set_ylabel('最悪相対誤差の下限（%）')
axs[1].legend(loc='lower right',ncol=1)
save(f,'tolerance')
f,axs=charts(2,3.4)
z=pd.read_csv('data/stream.csv.gz').query('b==31 and target=="mask"')
bb=pd.read_csv('data/bounded.csv')
tt=[1.e-4,1.e-6,1.e-8,0.]
for j,(key,label,c) in enumerate([('third_early','濃度 3 成分',navy),('prior','全濃度 ＋ 上下限',gray),('flux_early','濃度 2 成分 ＋ 流束',teal)]):
    v=(z.query('method==@key') if key!='prior' else bb)
    hs=[sum(v[v.tol==t].err<.01) for t in tt]
    x=np.arange(4)+.25*(j-1)
    q=axs[0].bar(x,hs,width=.23,color=c,label=label)
    axs[0].bar_label(q,padding=2,fontsize=8)
    t=v[v.tol==1.e-6].groupby('d').err.median()*100
    axs[1].plot(range(3),t,'o-',c=c,label=label)
axs[0].set(xticks=range(4),xticklabels=['10⁻⁴','10⁻⁶','10⁻⁸','直接解'],ylim=(0,83),yticks=[0,24,48,72],ylabel='誤差 1% 未満の件数 / 72',xlabel='2D 反復解の相対残差しきい値')
axs[0].set_title('A　反復精度を上げると差は消える')
axs[1].set(xlabel='公称反応強度 d',xticks=[0,1,2],xticklabels=['1','4','8'],yscale='log',ylabel='相対誤差の中央値（%）',ylim=(.002,100),xlim=(-.18,2.18))
axs[1].axhline(1,ls='--',color=orange,lw=1)
axs[1].set_title('B　相対残差 10⁻⁶ での反応強度別の差')
axs[1].legend(loc='upper left',fontsize=9)
save(f,'cost')
