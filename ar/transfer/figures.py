import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Wedge
from matplotlib.ticker import FuncFormatter
from pathlib import Path
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.4,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#183448','axes.labelcolor':'#183448','axes.edgecolor':'#91A6B1','ytick.color':'#435E70','xtick.color':'#435E70'})
teal='#007A78';dark='#193950';rust='#BD4E2B';mut='#A6B7C4'
jp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=11.4)
x=pd.read_csv('sector/sector.csv')
w=pd.read_csv('sector/wallonly.csv')
p=pd.read_csv('power/control.csv')
fig,ax=plt.subplots(1,3,figsize=(9.0,3.24),gridspec_kw={'width_ratios':[1.,1.,1.64]})
for i,s in enumerate([1,-1]):
    a=ax[i];a.set_xlim(-1.06,1.06);a.set_ylim(-1.25,1.24);a.set_aspect('equal');a.axis('off')
    for j,val in enumerate(np.array([1,1,-1,1,1,-1,-1,-1])*s):
        a.add_patch(Wedge((0,0),1,j*45,(j+1)*45,width=.63,facecolor=teal if val>0 else '#F0B894',edgecolor='white',lw=2))
        t=np.pi*(j+.5)/4.
        a.text(.714*np.cos(t),.714*np.sin(t),str(j),ha='center',va='center',color='white' if val>0 else dark,fontsize=11)
    a.text(0,0,'AB'[i],ha='center',va='center',fontsize=17,weight='bold')
    y=x[(x.grid=='V')&(x.sign==s)&(x.t==1.)&(x['shift']==0)].iloc[0]
    a.text(0,-1.2,'U = %.2f%%'%(100*y.Jrms),color=dark,ha='center',fontsize=12)
a=ax[2]
for grid,color,mark in [('M',teal,'o'),('V',rust,'s')]:
    z=x[(x.grid==grid)&(x['shift']==0)].pivot(index='t',columns='sign',values='nbar')
    rel=200*(z[1]-z[-1])/(z[1]+z[-1])
    a.plot(z.index,rel,marker=mark,ms=5,color=color,label=grid,linestyle='-')
t=np.geomspace(.125,1.,50);a.plot(t,.09*t**3,'--',c=mut,label='ε³')
a.set(xscale='log',yscale='log',xticks=[.125,.25,.5,1],yticks=[.0001,.001,.01,.1],ylim=(.00008,.4),xlim=(.1,1.22))
a.set_xlabel('壁の変調振幅 ε',fontproperties=jp)
for b in [a.xaxis,a.yaxis]:b.set_major_formatter(FuncFormatter(lambda v,_:'%g'%v))
a.grid(axis='y',color='#D4E0E6',lw=.5)
a.set_title('平均電子密度の配置差（%）',fontproperties=jp,pad=10)
a.legend(loc='upper left',frameon=False,fontsize=9,borderpad=0,handlelength=1.2)
fig.text(.235,.09,'緑は高損失、橙は低損失',fontproperties=jp,ha='center')
fig.subplots_adjust(left=.008,right=.977,bottom=.193,top=.86,wspace=.37)
fig.savefig('sectors.png',dpi=200);plt.close()
z=p[p.method=='reference'];a=p[p.method=='frozen_self']
fig,ax=plt.subplots(1,2,figsize=(8.7,2.95),sharey=True)
for j,plot in enumerate(ax):
    for k,c0,marker,nam in [('M',teal,'s','M'),('V',rust,'o','V')]:
        row=z[(z.grid_or_seed==k)&(z.pair==j)].iloc[0]
        plot.plot([0,1],[row.exactI_pct,row.exactP_pct],color=c0,ls='-' if k=='V' else '--',lw=1.8 if k=='V' else 2.8,marker=marker,ms=6 if k=='V' else 7,label=nam,zorder=5)
    for ii,(_,b) in enumerate(a[a.pair==j].iterrows()):
        plot.plot([0,1],[b.exactI_pct,b.exactP_pct],color=mut,marker='.',lw=1.1,label='model' if ii==0 else None)
    plot.axhline(0,color=dark,lw=.8)
    plot.set(xlim=(-.19,1.19),ylim=(-.3,.132),xticks=[0,1]);plot.set_xticklabels(['電流一定','吸収電力一定'],fontproperties=jp)
    plot.set_title('回転対 '+str(j+1),fontproperties=jp,pad=6)
    plot.grid(axis='y',color='#DCE4EA',lw=.5)
ax[0].set_ylabel('粒子損失率の変化（%）',fontproperties=jp)
ax[1].legend(loc='lower left',frameon=False,fontsize=9,ncol=3,handlelength=1.4)
fig.subplots_adjust(left=.121,right=.975,top=.86,bottom=.17,wspace=.16)
fig.savefig('power.png',dpi=200);plt.close()
