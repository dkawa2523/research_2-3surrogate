import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd
import numpy as np
from pathlib import Path
ja=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if ja.exists():
    fm.fontManager.addfont(str(ja))
    mpl.rcParams['font.family']=fm.FontProperties(fname=str(ja)).get_name()
mpl.rcParams['axes.unicode_minus']=False
mpl.rcParams['font.size']=11
ink='#133047';teal='#007a71';red='#ba4827';grey='#475e73';light='#e5ebee'
ref=pd.read_csv('results/rays.csv')
P=pd.read_csv('pred.csv')
bins=np.array([16,17,18,19])
r=ref.iloc[bins]
fig=plt.figure(figsize=(11.2,5.25),dpi=182,facecolor='white')
ax=fig.add_axes([.076,.18,.89,.65])
for sp in ax.spines.values():sp.set_visible(False)
ax.set(xlim=(.48,4.52),ylim=(-1.12,.98),yticks=[-1.,-.5,0,.5,1],xticks=[1,2,3,4])
ax.tick_params(length=0,pad=8,colors=ink,labelsize=12)
ax.grid(axis='y',color=light,linewidth=1,alpha=.9)
ax.axhline(0,linewidth=1,color=grey)
p=P[(P.arm=='warm_goal')&(P.step==15)&(P.ray>=16)].C.to_numpy().reshape(4,2)
for j in range(4):
 w=j+1
 x=np.array([w-.235,w+.235]);v=r[['Vhalf','Vfull']].values[j];y=r[['Mhalf','Mfull']].values[j]
 ax.plot(x,v,color=teal,lw=2.7,label='細格子 V' if not j else None,marker='o',ms=8,zorder=3)
 ax.plot(x,p[j],ls=(0,(3,2)),lw=1.8,color=red,label='目的量選択の予測' if not j else None,marker='s',ms=6,mfc='white',zorder=4)
 ax.text(x[0],max(v[0],p[j,0])+.10,f'{v[0]:+.3f}',ha='center',va='center',color=teal,fontsize=12,weight='bold')
 ax.text(x[1],min(v[1],p[j,1])-.118,f'{v[1]:+.3f}',ha='center',va='center',color=teal,fontsize=12,weight='bold')
ax.set_xticklabels(['系列 '+str(j+1) for j in range(4)])
ax.legend(loc='lower right',bbox_to_anchor=(1,1.045),frameon=False,fontsize=12,ncol=2,labelcolor=ink)
fig.text(.037,.906,'電子密度の偏り C（%）',fontsize=14,color=ink,weight='bold')
fig.text(.52,.035,'各系列の左は半分の変調、右は最大変調。数字は細格子の値。線は両端を結んだもの。',ha='center',color=grey,fontsize=11)
fig.savefig('sign.png',facecolor='white')
fig=plt.figure(figsize=(11.2,4.55),dpi=182)
ax=fig.add_axes([.078,.19,.90,.60])
df=pd.read_csv('results/errors.csv')
for sp in ax.spines.values():sp.set_visible(False)
ax.set(ylim=(0,1.53),xlim=(-.65,15.65),xticks=np.arange(16),yticks=[0,.5,1.,1.5])
ax.tick_params(length=0,pad=6,colors=ink,labelsize=11)
ax.grid(axis='y',color=light,linewidth=.9);ax.set_axisbelow(True)
for j,(nm,step,txt,c) in enumerate([('warm_goal',15,'目的量選択',red),('warm_cubic',15,'三次学習',teal),('Taylor',5,'古典三次＋部分五次',ink)]):
 z=df[(df.arm==nm)&(df.step==step)&(df.ray<16)]
 ax.bar(np.arange(16)+(j-1)*.24,z.VHerr,width=.23,label=txt,color=c)
ax.axvline(7.5,ls='--',color=grey,lw=.7)
ax.axvline(11.5,ls='--',color=grey,lw=.7)
ax.legend(loc='lower right',bbox_to_anchor=(1.015,1.06),frameon=False,fontsize=11,ncol=3,labelcolor=ink)
fig.text(.04,.904,'H の絶対誤差（ポイント）',fontsize=13,color=ink,weight='bold')
for x,s in [(.292,'大振幅 8系列'),(.62,'壁のみ 4系列'),(.873,'強非線形 4系列')]:fig.text(x,.040,s,ha='center',fontsize=11,color=grey)
fig.savefig('miss.png',facecolor='white')
