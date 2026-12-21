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
from summary import *
from make import physical
def scaling():
    f,(a,b)=charts(height=3.7)
    v=pd.read_csv('../theory/scaling.csv').groupby('h').mean()
    t=pd.read_csv('vertical.csv').groupby('h').mean()
    for ax,u,title in [(a,v,'A   水平に閉じた電流'),(b,t,'B   電流面を90°回転')]:
        for k,name,c,sym in [('Z','軸方向電場',navy,'o'),('P','電力分布',orange,'s'),('Pt','総電力',teal,'^')]:
            ax.loglog(u.index,100*u[k],color=c,marker=sym,label=name,ms=5)
        ax.set(title=title,xlabel='部材による面内物性変化の倍率 η')
        ax.set_xticks(u.index,['1/1024','1/256','1/64','1/16','1/4','1'],fontsize=9)
        ax.set_yscale('log')
    a.set_ylabel('同じ観測から残る二点誤差下限（%）')
    a.set_ylim(1e-6,120)
    b.set_ylim(.9,60)
    b.set_yticks([1,2,4,10,20,40],['1','2','4','10','20','40'])
    b.legend(loc='lower left',ncol=2,fontsize=9.4)
    save(f,'scaling')
def mech():
    f,(a,b)=charts(height=3.35)
    d=pd.read_csv('../pair/pair.csv').query("kind=='reversed'")
    x=100*d.rho_z;y=100*d.rho_p
    a.scatter(x,y,s=17,c=teal,alpha=.8,edgecolor='white',lw=.25)
    a.set(xlabel='軸方向電場の二点下限（%）',ylabel='局所電力の二点下限（%）',title='A   同じ材料内で軸方向物性を反転')
    vals=100*d[['mat_norm','field_norm','z_norm','h_norm','rho_p']].mean().values
    b.barh(np.arange(5),vals[::-1],height=.63,color=[navy,teal,orange,gray,gray])
    b.set(yticks=range(5),yticklabels=['電力差全体','面内の再分配','軸方向の合計','軸方向の場','軸方向の物性'],xlim=(0,2.18),xlabel='全電力分布のノルム和に対する比（%）',title='B   差の各項の大きさ')
    for j,u in enumerate(vals[::-1]):b.text(u+.04,j,f'{u:.3f}',va='center',fontsize=10)
    save(f,'path')
def infofig():
    f,(a,b)=charts(height=3.46)
    u=physical(5);w=data(A,5);z=np.arange(1,N)/N
    a.plot(z,u[0,1:],color=navy,lw=2.8,label='真の分布')
    a.scatter(z,w[0,1:],s=15,color=teal,label='2Dから復元',zorder=4)
    a.plot(z,reverse(w)[0,1:],color=orange,ls='--',label='対応を反転')
    a.axhline(w[0,1:].mean(),color=gray,lw=1.6,label='材料平均')
    a.set(xlabel='校正した材料の深さ',ylabel='面内導電率（無次元）',title='A   母材の一例')
    a.legend(ncol=2,fontsize=8.8,loc='upper left');a.set_ylim(.9,4.35)
    d=df.query('k=="B" and pre==1 and m==3 and n==10').groupby('obs').P.mean()*100
    labels=['both','plane','axial','avg','reverse']
    b.barh(range(5),d[labels],color=[teal,teal,gray,gray,orange],height=.66)
    b.set(yticks=range(5),yticklabels=['両方向','面内だけ','軸方向だけ','材料平均','対応を反転'],xlim=(0,19.5),xlabel='電力分布の平均誤差（%）',title='B   どの方向の分布を残すか')
    for j,k in enumerate(labels):b.text(d[k]+.25,j,f'{d[k]:.2f}',va='center',fontsize=10)
    save(f,'profile')
def hidden():
    f,(a,b)=charts(height=3.5)
    u=pd.read_csv('unregistered.csv').pivot(index='i',columns='k',values='risk')*100
    a.scatter(u.forward,u.even,c=teal,s=22,alpha=.85)
    mx=u.forward.max()*1.04
    a.plot([0,mx],[0,mx],lw=1.3,color=gray,ls='--')
    a.set(title='A   対応が曖昧な64設計',xlabel='2Dの向きのまま予測（%）',ylabel='反転に不変な成分で予測（%）',xlim=[0,mx],ylim=[0,mx])
    z=pd.read_csv('order.csv').groupby('eta').mean()
    for k,name,col in [('floor','情報不足の下限',navy),('excess','最適中心からのずれ',teal),('regret','追加の二乗損失',orange)]:
        b.loglog(z.index,z[k],color=col,marker='o',ms=4.5,label=name)
    b.set_xticks(z.index,['1/16','1/8','1/4','1/2','1'])
    b.set(title='B   曖昧な成分の強さを変える',ylabel='相対量（無次元）',xlabel='符号が分からない成分の倍率')
    b.legend(loc='lower right',fontsize=9)
    save(f,'unreg')
def perf():
    f,(a,b)=charts(height=3.35)
    for ks,cl,txt in [(['M','L'],orange,'粗格子＋背景復元'),(['D','X'],gray,'補正を後だけに実施'),(['B'],teal,'補正を1〜4回先に実施')]:
        z=G.reset_index().query('k in @ks').sort_values('ms')
        a.scatter(z.ms,z.P,s=13,alpha=.65,color=cl)
        a.step(z.ms,z.P.cummin(),where='post',color=cl,lw=1.9,label=txt)
    a.legend(fontsize=8.4)
    a.set(title='A   実測した設定の時間と精度',xlim=(1.85,5.2),ylim=(.45,4.75),ylabel='局所電力の平均誤差（%）',xlabel='推論時間の中央値（ms）')
    x=losses(('M',12,0,8,0,.01))*100;y=losses(primary)*100
    b.plot([0,10],[0,10],ls='--',lw=1.2,color=gray)
    b.scatter(x,y,c=np.where(x>y,teal,orange),edgecolors='white',lw=.4,s=22)
    b.set(title='B   3 ms 枠での設計ごとの比較',xlabel='粗格子＋背景復元（%）',ylabel='補正を1回先に実施（%）')
    save(f,'budget')
def maps():
    f,axs=plt.subplots(2,3,figsize=(9.35,5.2),layout='constrained')
    for i,row in zip((435,473),axs):
        c=context(i);inp=inputs(i);J,b,L=inp;S=inflate(L,physical(c))
        P=power(spatial.solve_sigma(spatial.current(N,J,b),S,1e-9)[0],S)
        X=predict(inp,A,c,('M',12,0,8,0,.01));Y=predict(inp,A,c,primary)
        scale=P.max();v=[P[:,:,b]/scale,(X-P)[:,:,b]/scale,(Y-P)[:,:,b]/scale]
        vmax=max(abs(u).max() for u in v[1:])
        for j,(m,a) in enumerate(zip(v,row)):
            q=a.imshow(100*m.T,cmap='RdBu_r' if j else 'inferno',vmin=-100*vmax if j else 0,vmax=100*vmax if j else 100,origin='lower',interpolation='nearest')
            a.grid(False);a.set_xticks([]);a.set_yticks([])
            if i==435:a.set_title(['参照電力','背景復元の誤差','先に補正した誤差'][j],fontsize=12,loc='center')
            if not j:a.set_ylabel('設計 '+str(i))
            if j!=1:f.colorbar(q,ax=a,fraction=.046,pad=.04)
    save(f,'map')
if __name__=='__main__':
    scaling();mech();infofig();hidden();perf();maps()
