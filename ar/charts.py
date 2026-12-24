"""Figures for the Ar truncation and initialization study."""
import matplotlib;matplotlib.use('Agg')
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10.3,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#80a1ae','text.color':'#163849','axes.labelcolor':'#163849','xtick.color':'#345567','ytick.color':'#345567','axes.unicode_minus':False})
navy='#173e55';green='#007c70';red='#c14c22';gold='#ad8214';blue='#5472a1';gray='#7891a3'
def read(key):return pd.read_csv(f'scores/{key}.csv')
def save(f,n):
    f.savefig('fig/'+n+'.png',dpi=185,bbox_inches='tight',pad_inches=.10,facecolor='white');plt.close(f)
def title(ax,s):
    ax.set_title(s,color=navy,fontweight='bold',loc='left',fontsize=12,pad=8)
    ax.grid(alpha=.43,color='#b5c9d1',lw=.65)
    ax.set_axisbelow(True)
def ticks(a):
    a.set_xticks([.02,.04,.08],['0.02','0.04','0.08']);a.set_xlabel('非対称駆動の強さ ε');a.minorticks_off()
def graph():
    a=read('path');a=a[(a.amp3==1)&(a.amp4==0)]
    f,ax=plt.subplots(1,2,figsize=(10.2,3.53),layout='constrained')
    for axis,s in zip(ax,['0','45']):
        title(axis,'空間位相 '+s+'°')
        for k,c,m in zip(range(2,7),[gray,red,navy,gold,green],['o','D','s','o','v']):
            t=a[(a.K==k)&(a.eps<=.08)].sort_values('eps')
            axis.loglog(t.eps,abs(t[s]),color=c,marker=m,label='K = '+str(k),lw=1.9,ms=5)
        axis.set_ylim(1e-13,4e-4);ticks(axis)
        axis.set_ylabel('反転指標の絶対差 |ΔJ|')
    ax[0].legend(ncol=5,bbox_to_anchor=(1.1,-.21),loc='upper center',frameon=False,fontsize=10)
    save(f,'orders')
def rootplot():
    a=read('root_error')
    f,ax=plt.subplots(1,2,figsize=(10.2,3.15),layout='constrained')
    for axis,p in zip(ax,[0,45]):
        title(axis,'空間位相 '+str(p)+'°')
        t=a[a.phase==p];axis.set_ylabel('反転電流の絶対差 [mA]')
        for k,c in zip(['3','4'],[red,navy]):
            x=t.eps.to_numpy();y=abs(t[k]).to_numpy()
            axis.loglog(x,y,'o-',color=c,lw=2,ms=5,label='K = '+k)
            for xi,yi in zip(x,y):axis.annotate(f'{yi:.2f}',(xi,yi),textcoords='offset points',xytext=(0,6 if (p==0)==(k=='3') else -16),ha='center',color=c,fontsize=9.2)
        ticks(axis);axis.set_xlim(.016,.098);axis.set_ylim(.15,29)
        axis.set_yticks([.25,.5,1,2,4,8,16],['0.25','0.5','1','2','4','8','16'])
        axis.legend(loc='upper left',frameon=False,ncol=2,fontsize=9.5)
    save(f,'root')
def learning():
    u=read('trajectory');v=u[(u.ds=='A')];f,ax=plt.subplots(1,2,figsize=(10.2,3.48),layout='constrained')
    for a,field,label in zip(ax,['projected','J'],['A　射影した更新残差','B　未知配置の偏りの誤差']):
        title(a,label)
        for init,folder,nm,c,s in [('cold','task','3Dのみ・係数上限',red,'--'),('cold','guard','3Dのみ・実空間上限',blue,'-'),('warm','guard','2D初期化・実空間上限',green,'-')]:
            d=v[(v.init==init)&(v.folder==folder)]
            a.plot(d.step,d[field],ls=s,c=c,marker='o',label=nm,lw=1.9,ms=5)
        a.set_xticks([4,7,10,14,18]);a.set_xlabel('一列側の学習反復回数')
        if field=='projected':a.set_yscale('log');a.set_ylabel('更新前の残差 RMS')
        else:a.set_ylim(bottom=0);a.set_ylabel('J の平均絶対誤差 × $10^6$')
    ax[0].legend(ncol=3,bbox_to_anchor=(1.05,-.18),loc='upper center',frameon=False,fontsize=9.5)
    save(f,'learning')
def models():
    q=read('trunc');q=q[q.aux=='self']
    f,aa=plt.subplots(1,3,figsize=(10.1,2.92),layout='constrained')
    for a,metric,head in zip(aa,['miss','I','shift'],['A　判定の誤り [件]','B　反転電流 [mA]','C　移動量 [mA]']):
        title(a,head);x=np.arange(3)
        for i,(ds,color) in enumerate([('A',green),('B',navy)]):
            V=q[q.ds==ds].set_index('plan').loc[['K6','path','K2']]
            val=V[metric].values+(V.false.values if metric=='miss' else 0.)
            a.bar(x+.36*(i-.5),val,.33,color=color,label='集合'+ds)
            for j,v in enumerate(val):
                if np.isfinite(v):
                    a.text(x[j]+.36*(i-.5),v+(max(max(val),1)*.024),f'{v:.2f}' if metric=='shift' else f'{v:.0f}',ha='center',fontsize=9.1,color=color)
        a.set_xticks(x,['全位相6','4・3・4','全位相2']);a.set_ylim(0,1.26*max(1,a.get_ylim()[1]));a.set_xlabel('保持する方位波数の上限')
    aa[0].legend(loc='upper left',frameon=False,ncol=1,fontsize=9.5)
    save(f,'models')
if __name__=='__main__':
    graph()
    if Path('scores/root_error.csv').exists():rootplot()
    if Path('scores/trajectory.csv').exists():learning()
    if Path('scores/trunc.csv').exists():models()
