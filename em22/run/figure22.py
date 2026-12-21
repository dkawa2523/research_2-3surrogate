"""Figures based on the registered tests. Run in run/."""
from roi_forecast import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
ff=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if ff.exists():fm.fontManager.addfont(str(ff))
mpl.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'font.size':11.5,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#B3C3CF','axes.titleweight':'bold','text.color':'#12344A','axes.labelcolor':'#324B60','xtick.color':'#486377','ytick.color':'#486377','axes.titlecolor':'#112E45','axes.unicode_minus':False})
ink='#12344A';t='#007F77';o='#CF5925';blue='#3867A6';grey='#758CA0'
fig,ax=plt.subplots(2,2,figsize=(14.4,10.4))
fig.subplots_adjust(left=.09,right=.964,top=.845,bottom=.12,wspace=.30,hspace=.55)
fig.text(.047,.944,'外部コイルによる局所発熱の予測に必要な成分',fontsize=22,weight='bold')
fig.text(.047,.902,'電流が集計境界に沿うと一次の影響が消える。局所分布には電流保存を使い、軸方向の電流を復元する。',fontsize=13,color='#415B70')
def title(a,s):
    a.set_title(s,loc='left',fontsize=14,pad=14)
    a.grid(axis='y',color='#DCE5ED',lw=.8);a.set_axisbelow(True)
a=ax[0,0];title(a,'A   同じ面積・同じ基準電力で、境界を変える')
k,g,p,J,b,D=next(variants(0))
u=Green(g,p,np.ones(g.d)).incident(J,b)
P=g.power(u,np.stack([p*g.h,p*g.h])[:,:,None,None]).sum(axis=0)
U=u[:,-1];U=(U*np.exp(-1j*np.angle(U.ravel()[np.argmax(abs(U))]))).real
V,W=[(m+np.roll(m,-1,axis=1-i))*.5 for i,m in enumerate(U)]
a.set_axis_off();n=g.n
for l in [0,1]:
    b0=a.inset_axes([l*.51,.075,.47,.90]);b0.set_axis_off()
    b0.imshow(P.T,cmap=LinearSegmentedColormap.from_list('soft',['#eef4f7','#9ccac7','#147673']),extent=(0,1,0,1),origin='lower')
    X=(np.arange(n)+.5)/n
    b0.streamplot(X,X,V.T,W.T,color=ink,density=.56,linewidth=.83,arrowsize=.89)
    if l==0:b0.axvline(.5,color=blue,linewidth=3)
    else:b0.axhline(.5,color=o,linewidth=3)
    b0.text(.5,-.105,['左右に分割   ·   二次','前後に分割   ·   一次'][l],ha='center',transform=b0.transAxes,weight='bold',color=[blue,o][l])
a=ax[0,1];title(a,'B   軸方向物性が異なる二つの解の差')
r=pd.read_csv('roi_raw.csv').query("n==24 and h>0 and drive=='x'").groupby(['h','mask']).gap.median().unstack()
for c0,na,col,m in [('map','局所分布',ink,'o'),('front','前半分',o,'^'),('left','左半分',blue,'s')]:
    a.loglog(r.index,100*r[c0],color=col,marker=m,lw=2,label=na)
a.set_xticks([1/1024,1/128,.25,1],['1/1024','1/128','1/4','1'])
a.set_ylabel('二点下限の中央値（%）');a.set_xlabel('部材コントラスト  η');a.legend(loc='lower right',fontsize=10,frameon=False)
a=ax[1,0];title(a,'C   追加64設計の計算時間と局所電力誤差')
from audit_stats import read
z=read('audit_clock.csv','audit_score.csv').groupby('name')[['ms','err']].mean()
a.axvline(5,color='#C7D5DE',ls='--',lw=1.6)
for k0,s,col,m in [('J3','電流3成分',grey,'s'),('E','電場3成分',o,'^'),('J2','電流2成分',t,'o')]:
    w=z[z.index.str.startswith(k0)].sort_values('ms')
    a.scatter(w.ms,w.err,s=19,marker=m,color=col,alpha=.27)
    w=w.loc[w.err.cummin()==w.err]
    a.semilogy(w.ms,w.err,marker=m,label=s,lw=2,color=col)
a.set_xlabel('復元から分布出力までの平均時間（ms）');a.set_ylabel('平均相対誤差（%）')
a.legend(loc='upper right',fontsize=10,frameon=False)
a=ax[1,1];title(a,'D   円環流路の1モードから速度と流量を予測')
f=pd.read_csv('../flow3/out.csv').query('L==4').groupby('eta').mean(numeric_only=True)
for k0,s,col,m in [('err_u','速度の一次予測',t,'o'),('err_Q','流量の二次予測',blue,'D')]:
    a.loglog(f.index,100*f[k0],marker=m,label=s,lw=2,color=col)
a.legend(loc='lower right',fontsize=10,frameon=False)
a.set_xticks(f.index,['1/128','1/64','1/16','1/4','1/2','0.8']);a.set_xlabel('非軸対称な抵抗の振幅  η');a.set_ylabel('平均相対誤差（%）')
fig.text(.047,.029,'A は基準電力の深さ積分と上面電流の一位相。B は16配置。C は固定設定の平均値。線は各手法で最良値を更新した点を結ぶ。D は移流を除く線形の3次元流れ6設計。',fontsize=10.6,color='#53677d')
fig.savefig('../EM22_Figure.png',dpi=160)
