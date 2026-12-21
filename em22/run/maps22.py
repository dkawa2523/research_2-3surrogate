from audit22 import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
ff=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if ff.exists():fm.fontManager.addfont(str(ff))
mpl.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'font.size':12,'axes.titleweight':'bold','text.color':'#12344A','axes.labelcolor':'#324B60','xtick.color':'#486377','ytick.color':'#486377','axes.unicode_minus':False})
fig,ax=plt.subplots(2,4,figsize=(13,7.8))
fig.subplots_adjust(left=.047,right=.97,top=.83,bottom=.187,wspace=.12,hspace=.34)
fig.text(.047,.94,'局所吸収電力の断面と、誤差が集中する場所',fontsize=21,weight='bold')
fig.text(.047,.887,'追加64設計を電流2成分法の誤差順に並べ、32番目と最大の例を表示。各行は参照電力が最大になる高さ。',fontsize=13)
z=pd.read_csv('audit_score.csv').query('k=="J2+" and m==7').sort_values('err')
for row,i in enumerate(z.i.iloc[[31,63]]):
    c=cindex(i)
    rec=[capture(physical(c,72),tm,3) for tm in (False,True)]
    inp=layout22(i,int(i>=8032));J,b,lab=inp
    w=sample(physical(c));S=medium(lab,w)
    E,r=ref(Green(g,w[0],w[3]),J,b,S,1e-11);P=g.power(E,S)
    A=output(inp,rec,('J2+','harm',7,'both'))
    B=output(inp,rec,('E','harm',6,'both'))
    d0=np.unravel_index(P.argmax(),P.shape)[0]
    assert abs(norm(A-P)/norm(P)-z.loc[z.i==i,'err'].iloc[0])<1.e-10
    ea,eb=[norm(q-P)/norm(P)*100 for q in (A,B)]
    print(i,d0,ea,eb,np.max(abs(A-P))/P.max()*100,np.max(abs(B-P))/P.max()*100)
    for j,(x,title) in enumerate(zip([P,A,A-P,B-P],[f'参照解   #{i}','電流2成分の予測',f'電流法の差   {ea:.3f}%',f'電場法の差   {eb:.3f}%'])):
        a=ax[row,j];a.set_axis_off()
        a.set_title(title,pad=9,fontsize=14,color='#12344A')
        if j<=1:
            u=a.imshow(x[d0].T/P.max(),origin='lower',cmap='inferno',vmin=0,vmax=1,interpolation='nearest')
        else:
            v=a.imshow(x[d0].T/P.max()*100,origin='lower',cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
        if j==1:lim=max(abs(A-P).max(),abs(B-P).max())/P.max()*100
    q=fig.colorbar(v,ax=ax[row,2:],location='right',shrink=.91,pad=.016,aspect=22)
    q.set_ticks([-lim,0,lim]);q.set_ticklabels([f'{s:.2f}%' for s in [-lim,0,lim]])
    q=fig.colorbar(u,ax=ax[row,:2],location='right',shrink=.91,pad=.016,aspect=22);q.set_ticks([0,.5,1])
fig.text(.047,.101,'左2列は各設計の参照ピークを1にした分布。右2列は（予測 − 参照）を同じピークで割った値。赤は過大、青は過小。',fontsize=12.5)
fig.text(.047,.051,'右の色範囲は行ごとに共通。各見出しの数値は断面内の誤差ではなく、吸収領域全体の相対 L2 誤差。',fontsize=12.5)
fig.savefig('../EM22_Maps.png',dpi=160)
