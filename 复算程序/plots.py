"""从项目数据直接重建报告插图。使用微软雅黑，非 Windows 可配置等价的中文字库。"""
from analyse import *
from decimal import Decimal,ROUND_HALF_UP
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter,MaxNLocator
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib import patheffects as pe
F=R/'研究图表';F.mkdir(exist_ok=True)
fonts={k.name for k in fm.fontManager.ttflist}
cn=next((x for x in ['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei','PingFang SC'] if x in fonts),None)
if not cn: raise RuntimeError('需要微软雅黑、思源黑体或 Noto Sans CJK SC 中文字体')
navy='#133549';teal='#00786E';red='#B94116';sky='#2C6098';faint='#E2EAED';slate='#48616F';gold='#99621D'
cols=[teal,sky,'#79618A',red];p4=['#155A80','#078477','#CA642F','#71528E']
mpl.rcParams.update({'font.family':cn,'mathtext.fontset':'stix','font.size':11.6,'axes.titlesize':13.1,'axes.titleweight':'bold','axes.titlecolor':navy,'axes.unicode_minus':False,'axes.labelcolor':navy,'axes.labelsize':11.5,'text.color':navy,'xtick.color':slate,'ytick.color':slate,'xtick.labelsize':10.7,'ytick.labelsize':10.7,'lines.linewidth':2.5,'axes.linewidth':.7,'axes.edgecolor':'#B3C6CD','xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False,'legend.fontsize':10.4,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False})
def save(fig,name):
    fig.savefig(F/(name+'.png'),dpi=310,bbox_inches='tight',pad_inches=.055,facecolor='white')
    plt.close(fig)
def twin(h=3.1,gap=.29):
    fig,ax=plt.subplots(1,2,figsize=(8.35,h),gridspec_kw={'wspace':gap})
    return fig,ax
def grid(ax,xlabel='',title='',pct=True,lim=None):
    ax.set_axisbelow(True);ax.grid(axis='y',color=faint,lw=.85)
    ax.set_title(title,loc='left',pad=10)
    if xlabel:ax.set_xlabel(xlabel,labelpad=5)
    if pct:
        ax.set_ylim(0,1.02);ax.set_yticks([0,.25,.5,.75,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    if lim:ax.set_xlim(*lim)
    ax.tick_params(pad=5)
def vector(ax,xy,uv,colors,scale=.72,thick=.009,tip=3.8):
    ax.quiver(xy[:,0],xy[:,1],uv[:,0]*scale,uv[:,1]*scale,color=colors,pivot='middle',angles='xy',scale_units='xy',scale=1,width=thick,headwidth=tip,headlength=tip+0.4,headaxislength=tip+.4,zorder=3)
    ax.set_aspect('equal');ax.axis('off')
def diagrams():
    fig,axs=plt.subplots(1,3,figsize=(8.55,3.12),gridspec_kw={'wspace':.10})
    for i,(mode,g,title,pct) in enumerate([('v4',0,'四条竖带','51.03%'),('quad',0,'四个象限','85.51%'),('quad',.5,'象限间距增加半格','98.41%')]):
        ax=axs[i];xy,uv,_,_=layout(8,1.);z=zones(8,mode)
        xy=xy+g*np.c_[z%2,z//2]
        xy-=g/2
        ax.set_xlim(-.55,8.55);ax.set_ylim(8.55,-.55)
        vector(ax,xy,uv,[p4[v] for v in z],.79,.0115,3.2)
        ax.set_title(title,pad=5)
        ax.text(.5,-.015,pct,transform=ax.transAxes,ha='center',va='top',color=[navy,teal,teal][i],weight='bold',size=16)
    save(fig,'01_分区')
    fig,axs=plt.subplots(1,3,figsize=(8.5,2.15),gridspec_kw={'wspace':.17})
    for i,ax in enumerate(axs):
        xy,uv,c,J=layout(2,1.);flip=np.ones(len(xy));flip[[0,6][:i]]=-1
        if i==2:ax.add_patch(Rectangle((0,0),1,1,color='#FDEADD',zorder=-1))
        ax.scatter(*np.array([(x,y) for x in range(3) for y in range(3)]).T,s=13,color='#C6D8DA')
        vector(ax,xy,uv*flip[:,None],[teal if v==1 else red for v in flip],.66,.025,3.1)
        ax.set_xlim(-.3,2.3);ax.set_ylim(2.3,-.3)
        ax.set_title(['参考写入态','一根反向','两根反向'][i],pad=5)
        ax.text(.5,-.04,['全局 12 比 0','全局 11 比 1','局部 2 比 2，全局 10 比 2'][i],transform=ax.transAxes,ha='center',va='top',size=11.5)
    save(fig,'02_计票')
def geo():
    fig,(ax,ar)=twin(2.68,.28)
    f=pd.read_csv(P/'写入态连续扫描.csv')
    grid(ax,'长宽比 ρ','初态最低翻转代价（单位 D）',False,(1,2))
    ax.axhline(0,color=slate,lw=1.0);ax.set_ylim(-5.5,4.4)
    ax.plot(f.长宽比,f.最小代价,color=teal);ax.scatter([1.464446],[0],s=34,color=red,zorder=4)
    ax.text(1.51,.58,'ρ ≈ 1.464',color=red,weight='bold')
    ax.set_xticks([1,1.2,1.4,1.6,1.8,2])
    xy,uv,c,J=layout(8,1.464446012116);cost=2*J.sum(1);ii=abs(cost)<1e-6
    ar.set_title('最先失稳的四根磁体',loc='left',pad=10)
    vector(ar,xy,uv,np.where(ii,red,'#589491'),.6,.0095,3.0)
    ar.scatter(*xy[ii].T,s=154,edgecolors=red,facecolors='none',lw=1.5)
    ar.set_xlim(-.61,10.29);ar.set_ylim(7.25,-.65)
    save(fig,'03_几何')
def timeline():
    f=pd.read_csv(P/'等时追踪.csv')
    fig,(ax,ar)=twin(2.65,.23)
    for k,title in enumerate(['曾平票的小格占比','发生过全局平票的轨迹占比']):
        a=(ax,ar)[k]
        grid(a,'相对时间 t',title,True,(0,20))
        a.set_xticks([0,5,10,15,20])
    for (rho,q),col in zip(f.groupby('长宽比'),cols):
        ax.plot(q.时间,q.局部累计比例,color=col,label=f'ρ = {rho:g}')
        ar.plot(q.时间,q.全局失效概率,color=col)

    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=4,bbox_to_anchor=(.51,-.24))
    ar.text(19.9,.843,'79.22%',ha='right',color=red,weight='bold')
    ar.text(19.5,.07,'其余三组均不超过 0.07%',ha='right',color=slate,size=10)
    save(fig,'05_同批')
def mechanism():
    fig,(ax,ar)=twin(2.55,.26)
    d=pd.read_csv(D/'机制对照.csv')
    grid(ax,'相对时间 t','同一时刻的累计中断率',True,(0,10))
    grid(ar,'累计翻转次数 K','相同翻转次数下的累计中断率',True,(0,500))
    for m,col,lab,style in [('偶极耦合',teal,'全偶极耦合','-'),('独立半速',red,'独立磁体','-'),('独立初速匹配',sky,'匹配初始总速率','--')]:
        for a,coord in [(ax,'t'),(ar,'K')]:
            q=d[(d.模型==m)&(d.横轴==coord)]
            a.plot(q.取值,q.全局首次平票率,ls=style,color=col,label=lab,marker='o' if m=='偶极耦合' else None,ms=4)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=3,bbox_to_anchor=(.51,-.25))
    ar.axvline(250,lw=1.1,color=slate,linestyle=':')
    ar.text(264,.13,'19.63%',color=teal,weight='bold')
    ar.text(124,.79,'约 72%',color=red,weight='bold')
    save(fig,'06_机制')
def capacity():
    fig,(ax,ar)=twin(2.55,.27)
    g=pd.read_csv(D/'批次统计.csv')
    grid(ax,'长宽比 ρ','改变读出位数',True,(.95,2.05))
    grid(ar,'长宽比 ρ','同为四位，改变分区',True,(.95,2.05))
    for a,groups in [(ax,[('one','一位',teal),('v2','双位',sky),('v4','四位',red)]),(ar,[('quad','四象限',teal),('h4','横条',sky),('v4','竖条',red)])]:
        for mode,name,col in groups:
            q=g[(g.batch=='main')&(g['mode']==mode)]
            a.plot(q.rho,q.S20,color=col,marker='o',ms=5.5,label=name)
        a.set_xticks([1,1.4,1.5,2],['1','1.4','1.5','2'],fontsize=9.6)
        a.legend(loc='upper center',ncol=3,bbox_to_anchor=(.49,-.29),columnspacing=1.14,handlelength=1.25,handletextpad=.42,fontsize=10.1)
    save(fig,'07_容量')

def heat():
    samples=[get('validation',m) for m in ['v4','vb4','quad']]+[get('confirm','quad',gap=.5)]
    data=np.stack([(x>20).mean(1) for x in samples]).reshape(4,2,8)
    fig,axs=plt.subplots(1,2,figsize=(8.15,3.3),gridspec_kw={'wspace':.34})
    cm=LinearSegmentedColormap.from_list('rate',[(0,'#F5CBB5'),(.35,'#FCEBDE'),(.62,'#E9F1F4'),(.8,'#9FCEC8'),(1,'#006C68')])
    for t,ax in enumerate(axs):
        z=data[:,t,:].T
        ax.imshow(z,cmap=cm,vmin=0,vmax=1,aspect='auto')
        ax.xaxis.tick_top();ax.set_xticks(range(4),['原竖条','等数竖条','四象限','加半格'],fontsize=10.2,color=navy)
        ax.set_yticks(range(8),[format(i+8*t,'04b') for i in range(8)],color=navy)
        ax.set_xticks(np.arange(-.5,4),minor=True);ax.set_yticks(np.arange(-.5,8),minor=True)
        ax.grid(which='minor',lw=1.9,color='white');ax.tick_params(which='minor',length=0)
        for sp in ax.spines.values():sp.set_visible(False)
        for (y,x),v in np.ndenumerate(z):
            ax.text(x,y,str((Decimal(str(round(v,8)))*100).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)),ha='center',va='center',color='white' if v>.921 else navy,size=10.6,weight='bold' if v<.1 or (x==3 and v<.97) else 'normal')
    save(fig,'08_逐字')
def gap():
    fig,(ax,ar)=twin(2.8,.27)
    f=pd.read_csv(D/'全写入值稳定性.csv')
    grid(ax,'增加的间距 g','16 种写入值中的最低代价',False,(0,1.015))
    ax.plot(f.gap,f.minimum,color=teal);ax.axhline(0,lw=1.1,color=slate)
    ax.set_yticks([-8,-6,-4,-2,0,2],['−8 D','−6 D','−4 D','−2 D','0','2 D'])
    ax.plot([.4636566],[0],'o',ms=6,color=red)
    ax.vlines(.4636566,-9,0,color=slate,ls=':',lw=1)
    ax.text(.497,-2.15,'g ≈ 0.464',color=red,weight='bold')
    g=pd.read_csv(D/'批次统计.csv')
    q=g[(g.batch=='spacing')&(g.fixed==0)&(g.gap<=1)]
    grid(ar,'增加的间距 g','连续读到 t = 20 的比例',False,(0,1.015))
    ar.set_ylim(.57,1.02);ar.set_yticks([.6,.7,.8,.9,1]);ar.yaxis.set_major_formatter(PercentFormatter(1,0))
    ar.plot(q.gap,q.S20,color=teal,marker='o',ms=4.5,label='16 字平均')
    ar.plot(q.gap,q.worst20,color=red,marker='s',ms=4,label='最低单字比例')
    ar.axvline(.5,lw=1.2,color=slate,ls=':')
    ar.legend(loc='lower right')
    save(fig,'09_间距')
def stress():
    fig,(ax,ar)=twin(2.5,.25)
    curves=pd.read_csv(D/'分字组时间曲线.csv')
    for a,T,tag,title in [(ax,1.6,'stress','T* = 1.6，跟踪到 t = 100'),(ar,2.,'hot','T* = 2.0，跟踪到 t = 140')]:
        x=curves[(curves.batch==tag)&(curves.Tstar==T)&(curves.字组=='全部')]
        grid(a,'相对时间 t',title,True,(0,x.t.max()))
        a.plot(x.t,x.半格,color=teal,label='间距增加半格')
        a.plot(x.t,x.连排,color=red,label='原四象限')
        if T==1.6:
            a.text(99,.83,'70.77%',color=teal,weight='bold',ha='right')
            a.text(99,.13,'23.41%',color=red,weight='bold',ha='right')
        else:
            a.set_xticks([0,20,50,80,100,140])
            a.annotate('约在 t = 97 交叉',xy=(97,.096),xytext=(53,.42),fontsize=10.4,arrowprops=dict(arrowstyle='->',color=slate,lw=1.1))
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.51,-.25))
    save(fig,'10_长时')
def robust():
    fig,(ax,ar)=twin(2.43,.31)
    s=pd.read_csv(D/'批次统计.csv')
    q=s[s.batch=='size']
    grid(ax,'阵列边长 L（格）','同样四位，改变阵列尺寸',True,(3.3,12.7))
    for mode,name,col in [('vb4','等数竖条',red),('quad','四象限',teal)]:
        z=q[q['mode']==mode];ax.plot(z.L,z.S20,color=col,marker='o',ms=6,label=name)
    ax.legend(loc='upper left');ax.set_xticks([4,8,12])
    z=pd.read_csv(D/'扰动汇总.csv')
    ar.set_title('加半格后的保持率增益',loc='left',pad=10)
    ar.set_xlim(11.3,13.4);ar.set_xticks([11.5,12,12.5,13]);ar.set_ylim(-.5,3.5)
    ar.set_yticks(np.arange(4),['位置','磁矩','易轴','合并'][::-1])
    ar.set_xlabel('百分点');ar.grid(axis='x',color=faint,lw=1,zorder=0)
    ar.errorbar(z.增益*100,np.arange(4)[::-1],xerr=np.array([z.增益-z.配对区间下限,z.配对区间上限-z.增益])*100,fmt='o',color=teal,lw=2,capsize=4)
    save(fig,'11_扰动')
def apamea():
    fig,(ax,ar)=twin(2.53,.23)
    x=pd.read_csv(P/'Apamea同位置时间对照.csv');x=x[x.方案=='逐帧位置']
    grid(ax,'温度（K）','同一位置的帧间净变向率',False,(247,313))
    ax.set_ylim(0,.162);ax.set_yticks([0,.04,.08,.12,.16]);ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.plot(x.温度_K,x.低组变向率,marker='o',color=red,label='低代价时段',ms=5.5)
    ax.plot(x.温度_K,x.高组变向率,marker='o',color=teal,label='高代价时段',ms=5.5)
    ax.set_xticks([250,270,290,310]);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.31),ncol=2,handlelength=1.4,columnspacing=1)
    q=pd.read_csv(D/'成像留后检验.csv')
    grid(ar,'温度（K）','留出时段的预测误差降幅',False,(245,315))
    ar.bar(q.温度,100*q.改善/q.基线Brier,color=[teal if k==290 else '#5B829A' for k in q.温度],width=6.8)
    ar.set_ylim(0,12);ar.set_yticks([0,3,6,9,12]);ar.yaxis.set_major_formatter(PercentFormatter(100,0))
    ar.set_xticks(q.温度);ar.tick_params(axis='x',labelsize=9.8)
    save(fig,'13_成像')
def tolfig():
    q=pd.read_csv(D/'间距容差汇总.csv');q=q[q.批次=='验证']
    d=pd.read_csv(D/'间距容差动态汇总.csv').iloc[:2]
    fig,(ax,ar)=twin(2.32,.28)
    for a,src,labels,title in [(ax,q,['通过比例','下限','上限'],'初态通过率（2,000 片）'),(ar,d,['估计','下限','上限'],'连续保持率（160 片）')]:
        y,l,h=[src[k].to_numpy() for k in labels]
        a.set_title(title,loc='left',pad=9)
        a.set_axisbelow(True);a.grid(axis='y',color=faint,lw=.8)
        a.bar([0,1],y,width=.55,color=[sky,teal])
        a.set_xticks([0,1],['0.5 格','0.6 格'])
        a.set_ylim(0,1.17);a.set_xlim(-.58,1.58)
        a.set_yticks([0,.25,.5,.75,1]);a.yaxis.set_major_formatter(PercentFormatter(1,0))
        for j,val in enumerate(y):
            a.text(j,val+.045,f'{100*val:.2f}%',ha='center',va='bottom',weight='bold',size=12.1)
    save(fig,'12_容差')
if __name__=='__main__':
    from edgeplot import draw as boundary_map
    for f in [diagrams,geo,boundary_map,timeline,mechanism,capacity,heat,gap,stress,robust,tolfig,apamea]:
        f();print(f.__name__,flush=True)

