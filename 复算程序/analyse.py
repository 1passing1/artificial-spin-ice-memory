"""由逐轨迹首达时间重建表、分层区间和能量判据。"""
from design import *
import pandas as pd
from scipy.stats import beta,rankdata
from scipy.optimize import brentq
from collections import defaultdict
from math import sqrt
P=R/'原始研究'/'主项目'/'数据'
BATCHES='pilot main temperature cross validation spacing border size long confirm stress factor hot near'.split()
def write(x,name):pd.DataFrame(x).to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
def table(tag):
    f=pd.read_csv(D/(tag+'.csv'),dtype={'word':str})
    for c,d in [('Tstar',1.6),('gap',0.),('fixed',0),('cross',1.),('method','gillespie')]:
        if c not in f:f[c]=d
    return f
def get(tag,mode=None,rho=1.,T=1.6,gap=0.,fixed=0,L=8):
    f=table(tag)
    q=(f.rho==rho)&(f.Tstar==T)&(f.gap==gap)&(f.fixed==fixed)&(f.L==L)
    if mode is not None:q&=(f['mode']==mode)
    f=f[q].sort_values('word');assert len(f)>0 and len(f.word.unique())==len(f)
    with np.load(D/(tag+'.npz')) as z:
        return np.array([z[k] for k in f.key])
def wilson(h,n):
    z=1.95996398454;p=h/n;c=(p+z*z/(2*n))/(1+z*z/n)
    d=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0,c-d),min(1,c+d)
def mean_se(x):
    # 等权、固定字分层的均值与蒙特卡洛标准误。分层间差异不计入抽样误差。
    x=x.astype(float)
    assert x.ndim==2
    return x.mean(),np.sqrt(x.var(axis=1,ddof=1).sum()/x.shape[1])/len(x)
def delta(a,b):
    a,sa=mean_se(a);b,sb=mean_se(b);d=a-b
    hw=1.96*np.sqrt(sa*sa+sb*sb)
    return d,d-hw,d+hw
def all_stats():
    overall=[];byword=[];seeds=set();ncount=0
    for tag in BATCHES:
        entries=table(tag)
        assert len(entries.seed)==len(set(entries.seed))
        assert not (seeds&set(entries.seed)); seeds.update(entries.seed)
        gr=['L','rho','Tstar','mode','gap','fixed','cross','method','H']
        ncount+=entries.n.sum()
        with np.load(D/(tag+'.npz')) as z:
            for idx,x in entries.groupby(gr,sort=False):
                x=x.sort_values('word')
                h=float(x.H.iloc[0]);ns=int(x.n.iloc[0])
                assert x.word.tolist()==[format(i,'0%db'%len(x.word.iloc[0])) for i in range(len(x))]
                t=np.array([z[q] for q in x.key])
                assert t.shape==(len(x),ns) and not np.isnan(t).any() and (t>0).all()
                assert (t[np.isfinite(t)]<=h).all()
                np.testing.assert_array_equal((t<=h).sum(axis=1),x.events.to_numpy())
                np.testing.assert_allclose(np.minimum(t,h).mean(axis=1),x.rmst.to_numpy(),atol=1e-10)
                final=np.nan
                if 'full' in x and x.full.iloc[0]==1:
                    sums=np.stack([z[k+'_end'] for k in x.key])
                    first=np.stack([z[k+'_hit'] for k in x.key])
                    np.testing.assert_array_equal(t,first.min(axis=2))
                    correct=(sums>0).all(2)
                    assert np.all(correct[t>h])
                    final=correct.mean()
                desc={'batch':tag,**dict(zip(gr,idx))}
                prob,se=mean_se(t>20);rm,rse=mean_se(np.minimum(t,h));each=(t>20).mean(axis=1)
                assert np.unique(x.n).size==1
                q=ns*len(t)
                srt=np.sort(t.ravel());med=srt[(q-1)//2]
                row={**desc,'n':q,'n_word':ns,'kept20':(t>20).sum(),'S5':(t>5).mean(),'S10':(t>10).mean(),'S20':prob,'S20_se':se,'worst20':min(each),'best20':max(each),'S_H':(t>h).mean(),'RMST':rm,'RMST_se':rse,'median':med,'end_correct':final}
                overall.append(row)
                for j,w in enumerate(x.word):
                    n=ns;kept=int((t[j]>20).sum())
                    lo,hi=wilson(kept,ns)
                    bound=beta.ppf(.05/len(x),kept,n-kept+1) if kept else 0
                    byword.append({**desc,'word':w,'n':ns,'kept20':kept,'S20':kept/n,'Wilson_lo':lo,'Wilson_hi':hi,'simult_lower':bound,'S_H':(t[j]>h).mean(),'RMST':np.minimum(t[j],h).mean(),'min_dE':x.iloc[j].min_dE,'W0':x.iloc[j].W0})
    write(overall,'批次统计');write(byword,'逐字统计')
    print('simulations',int(ncount),len(overall),len(byword),flush=True)
    cols=[]
    def add(metric,a,b):
        d,lo,hi=delta(a,b);cols.append(dict(comparison=metric,target=a.mean(),baseline=b.mean(),diff=d,lo=lo,hi=hi))
    v=get('validation','v4');vb=get('validation','vb4');q=get('validation','quad');g=get('confirm','quad',gap=.5)
    for desc,a,b in [('四象限减原竖条',q,v),('四象限减等数竖条',q,vb),('等数竖条减原竖条',vb,v),('半格减四象限',g,q),('半格减原竖条',g,v)]:
        add(desc+'_S20',a>20,b>20);add(desc+'_RM20',np.minimum(a,20),np.minimum(b,20))
    hotrows=[]
    for tag,T,H in [('stress',1.2,100),('stress',1.6,100),('stress',2.,100),('hot',2.,140)]:
        a=get(tag,'quad',T=T,gap=.5);b=get(tag,'quad',T=T)
        for horizon in [20,100,H] if H>100 else [20,100]:
            add(f'{tag}_T{T:g}_S{horizon}',a>horizon,b>horizon)
        add(f'{tag}_T{T:g}_RM{H}',np.minimum(a,H),np.minimum(b,H))
        for fam,ix in [('全部',list(range(16))),('同值',[0,15]),('混合',list(range(1,15))),('对角',[6,9])]:
            for tm in range(H+1):
                left=a[ix]>tm;right=b[ix]>tm
                hotrows.append([tag,T,fam,tm,left.mean(),right.mean(),*delta(left,right)])
    write(cols,'主要比较')
    write(pd.DataFrame(hotrows,columns='batch Tstar 字组 t 半格 连排 差 差下限 差上限'.split()),'分字组时间曲线')

def minimum(g):
    z,J,_,_=matrix(8,1.,'quad',g,0)
    B=J@(z[:,None]==np.arange(4))
    inner=B[np.arange(len(z)),z]
    worst=2*(inner-np.abs(B).sum(1)+np.abs(inner))
    target=(1-2*((np.arange(16)[:,None]>>(3-z[None,:]))&1))
    exact=2*target*(target@J)
    np.testing.assert_allclose(worst,exact.min(0),atol=5.e-12)
    i=np.argmin(worst)
    return float(worst[i]),int(i),int((worst<0).sum()),int((exact.min(1)<0).sum()),'/'.join(format(k,'04b') for k in np.flatnonzero(np.abs(exact.min(1)-worst[i])<1e-9))
def energy():
    roots=pd.read_csv(P/'写入态稳定性.csv')
    out=[]
    for L,rho in zip(roots.L,roots.变号位置):
        xy,ax,c,J=layout(int(L),rho);indices=np.where(np.abs(2*J.sum(axis=1))<1.e-7)[0]
        for i in indices:
            x,y=xy[i]/[np.sqrt(rho),1/np.sqrt(rho)]
            out.append(dict(L=L,rho=rho,index=i,x_a=x,y_b=y,vertical=int(abs(ax[i,1])==1),dE=2*J[i].sum()))
        assert len(indices)==4
    write(out,'初始失稳位置')
    crit=brentq(lambda g:minimum(g)[0],.4,.5,xtol=1.e-12)
    print('critical gap',crit,minimum(crit),minimum(.5))
    out=[]
    for g in sorted([*np.linspace(0,1,201),crit]):
        mn,i,num,nwords,ws=minimum(g)
        out.append(dict(gap=g,area=(8+g)**2,minimum=mn,index=i,negative_sites=num,negative_words=nwords,worst_words=ws))
    write(out,'全写入值稳定性')
    # 逐磁体验证几何和能量符号，通过全能量差核对局部场计算。
    for rho in (1.,1.4,1.5,2.):
        xy,ax,c,J=layout(8,rho)
        assert np.max(abs(J-J.T))<1e-11
        for mode in ('one','v2','v4','vb4','quad'):
            z=zones(8,mode);m=z.max()+1
            for i in range(2**m):
                a=1-2*((i>>(m-1-z))&1)
                js=J*a[:,None]*a[None,:]
                assert np.allclose(js,J*(-a[:,None])*(-a[None,:]))
                flips=np.tile(a,(len(J),1));flips[np.diag_indices(len(J))]*=-1
                np.testing.assert_allclose(2*js.sum(1),-.5*((flips@J)*flips).sum(1)+.5*a@J@a,atol=2e-10)
    for mode in ['v4','vb4','quad']:
        q=table('validation');q=q[q['mode']==mode];np.testing.assert_allclose(q.E0,q.E0.to_numpy()[::-1])
    J0=matrix(8,1.,'quad',.5,0)[1];J1=matrix(8,1.,'quad',.5,1)[1]
    np.testing.assert_allclose(J1,J0*(8.5/8)**3,atol=5e-12)
    for rho in [1.,1.4,1.5,2.]:
        z=zones(8,'quad');J=layout(8,rho)[3]
        A=J.copy();A[z[:,None]!=z[None,:]]=0
        for i in range(16):
            s=1-2*((i>>(3-z))&1);np.testing.assert_array_equal(A*s[:,None]*s[None,:],A)
def history():
    f=pd.read_csv(P/'逐轨迹首达.csv');f=f[f.长宽比==2]
    assert len(f)==10000
    t=np.where(f.首达事件,f.观测时长,np.inf);x=f.时刻5累计格数.to_numpy()
    assert (t<=5).sum()==27 and (t<=20).sum()==7922
    a=np.load(D/'mech0.npz')
    k=np.flatnonzero(a['ts']==5)[0]
    hold=a['t'][:,k];tau=a['tau'];y=hold[:,2]
    rows=[];stat=[]
    for lab,times,cnt,scores in [('原始66004',t,x,{'曾平格数':x}),('独立模拟',tau,y,{'曾平格数':y,'瞬时平格数':hold[:,3],'反向磁体数':(144-hold[:,4])/2,'翻转数':hold[:,0]})]:
        ok=times>5;fail=(times[ok]<=20)
        for name,v in scores.items():
            u=v[ok].astype(int);mx=int(u.max())+1;pos=np.bincount(u[fail],minlength=mx);neg=np.bincount(u[~fail],minlength=mx)
            def au(a,b):return ((np.cumsum(b,axis=-1)-.5*b)*a).sum(-1)/(a.sum(-1)*b.sum(-1))
            auc=au(pos,neg)
            rng=np.random.default_rng(99001)
            boot=au(rng.multinomial(pos.sum(),pos/pos.sum(),5000),rng.multinomial(neg.sum(),neg/neg.sum(),5000))
            lo,hi=np.quantile(boot,[.025,.975])
            stat.append(dict(来源=lab,指标=name,样本数=ok.sum(),AUC=auc,区间下限=lo,区间上限=hi))
        for left,right in [(0,15),(16,31),(32,47),(48,64),(32,64)]:
            mask=ok&(cnt>=left)&(cnt<=right);num=mask.sum();h=(times[mask]<=20).sum()
            if num:
                rows.append([lab,left,right,num,h,h/num,*wilson(h,num),num/len(cnt),*wilson(num,len(cnt))])
    write(pd.DataFrame(rows,columns='批次 左 右 仍可读数 随后中断数 随后中断率 下限 上限 联合率 联合下限 联合上限'.split()),'轨迹分组')
    write(stat,'早期指标区分度')
    # 检查原始局部计数和同批等时统计
    g=pd.read_csv(P/'等时追踪.csv');g=g[g.长宽比==2]
    for tm in (1,5,10,15,20):
        sub=g[g.时间==tm].iloc[0];assert sub.全局失效次数==(t<=tm).sum()
        assert abs(sub.局部累计比例-f[f'时刻{tm}累计格数'].mean()/64)<1.e-10
    print(pd.DataFrame(stat).round(5))
    print('half joint',rows[3])
def main():
    all_stats();energy();history()
    print('all validations passed')
if __name__=='__main__':main()

