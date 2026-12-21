"""Figures from saved diagnostics. Run inside run/."""
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager as fm,pyplot as plt
from matplotlib.ticker import ScalarFormatter
from pathlib import Path
font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():fm.fontManager.addfont(str(font))
mpl.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'font.size':11.4,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#B3C3CF','axes.titleweight':'bold','text.color':'#12344A','axes.labelcolor':'#324B60','xtick.color':'#486377','ytick.color':'#486377','axes.titlecolor':'#112E45','axes.unicode_minus':False})
ink='#12344A';t='#007F77';o='#CF5925';blue='#3669AA';grey='#71859A'
f,ax=plt.subplots(2,2,figsize=(14.2,10.2))
f.subplots_adjust(left=.097,right=.961,top=.835,bottom=.118,wspace=.3,hspace=.55)
f.text(.045,.945,'2D観測から、3Dで省ける計算を見分ける',fontsize=22,weight='bold')
f.text(.045,.904,'導体の渦電流モデル  ｜  既存96設計で原因を調べ、未見192設計と追加256設計で予測を評価',fontsize=13,color='#415B70')
for a in ax.ravel():
    a.grid(axis='y',color='#DCE5ED',lw=.8);a.set_axisbelow(True)
def title(a,s):
    a.set_title(s,loc='left',fontsize=14,pad=14)
a=ax[0,0];title(a,'A   電流シート近傍の面内導電率が効く')
g=pd.read_csv('factor21_local.csv')
v=g[['base','far','near','host']].mean()
a.bar(range(4),v,width=.59,color=[grey,grey,t,blue])
for j,value in enumerate(v):a.text(j,value+.028,f'{value:.3f}%',ha='center',weight='bold')
a.set_xticks(range(4),['置換なし','遠方3層','近傍3層','母材全層'])
a.set_ylim(0,1.04);a.set_ylabel('局所電力の誤差（%）');a.set_xlabel('真値に置き換えた範囲  ·  79条件')
a=ax[0,1];title(a,'B   同じ半体積でも、残る誤差の次数が違う')
d=pd.read_csv('mix21.csv').query('eta==delta and phi_pi==0 and eta>0 and eta<=0.25').groupby('eta').mean()
for col,name,c,m in [('P','局所分布',o,'o'),('left','左半分',ink,'^'),('half','下半分',blue,'D'),('profile','全断面の高さ分布',t,'s')]:
    a.loglog(d.index,d[col]*100,marker=m,lw=2.1,color=c,label=name,ms=6)
a.set_xticks(d.index,['1/1024','1/256','1/64','1/16','1/4'])
a.set_xlabel('構造の変化量と鉛直駆動比  η = δ  ·  同相');a.set_ylabel('二点から求めた誤差下限（%）')
a.legend(frameon=False,ncol=1,fontsize=9.8,loc='upper left',handlelength=1.7)
a=ax[1,0];title(a,'C   TE単独が有利な設計を事前に順位付け')
d=pd.read_csv('out21.csv').query('drive=="h" and n==10').pivot(index='i',columns='k',values='err')*100
p=pd.read_csv('pre21.csv').set_index('i');x=p.score
y=d.tm-d.te
a.set_xscale('log');a.scatter(x,y,c=np.where(y>0,o,grey),s=23,alpha=.77,lw=0)
a.axvline(.02,ls='--',lw=1.4,color=ink);a.axhline(0,color=ink,lw=1)
a.text(.03,.91,'TEの誤差が小さい',transform=a.transAxes,color=o,weight='bold');a.text(.03,.82,'AUC  0.920',transform=a.transAxes,fontsize=12)
a.text(.53,.04,'TMの誤差が小さい',transform=a.transAxes,color=ink)
a.set_xticks([.003,.01,.02,.05,.1,.3],['.003','.01','.02','.05','.1','.3'])
a.set_xlabel('TM取得後の指標  q / ρ  ·  破線は選択閾値');a.set_ylabel('従来法のTM誤差 − TE誤差（ポイント）')
a=ax[1,1];title(a,'D   選択時間を含めると、固定策が有力')
e=pd.read_csv('choice_out21.csv').query('noise==0').pivot(index='i',columns=['k','n'],values='err')*100
r=pd.read_csv('route21.csv');ms=pd.read_csv('e2e21.csv').groupby('rule').ms.median()
for i,(k,label,c,off) in enumerate([('tm10','TM 10',grey,(6,2)),('both10','両方 10',blue,(6,0)),('tm12','TM 12',grey,(12,3)),('both12','両方 12',blue,(6,2)),('score','q / ρ で配分',o,(-86,6)),('at','高さだけで配分',t,(-96,-3))]):
    if k in r.columns:v=e['both4',10].where(np.repeat(r[k].to_numpy(),4),e['tm4',12])
    else:v=e['tm4' if k.startswith('tm') else 'both4',int(k[-2:])]
    a.scatter(ms[k],v.mean(),color=c,s=88,marker='D' if k in r else 'o',zorder=3)
    a.annotate(label,(ms[k],v.mean()),xytext=off,textcoords='offset points',fontsize=11,color=c,weight='bold')
a.set_ylim(.69,.85);a.set_xlim(2.57,5.82);a.set_xlabel('1設計当たりの実行時間（ms）');a.set_ylabel('局所電力の誤差（%）')
f.text(.045,.027,'A は原因診断、B は8設計を使った弱い変化の試験。C は従来の復元法、D は復元法を修正した後の比較。10・12 は3D補正格子の一辺の分割数。',fontsize=10.8,color='#50687B')
f.savefig('../EM21_Figure.png',dpi=165,facecolor='white')
