"""从总能量差、首事件抽样和轨迹记录核验边界效应，不调用模拟器。"""
from pathlib import Path
import csv
import numpy as np
D=Path(__file__).resolve().parents[1]/'研究数据'

def read(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def independent(k,rho):
    # 以各格点为序生成磁体，不使用模拟程序的几何或耦合矩阵。
    centers=[]; axes=[]
    for y in range(k+1):
        for x in range(k+1):
            u=(-1)**(x+y)
            if y<k:
                centers.append((x,y+.5))
                axes.append((0,-u))
            if x<k:
                centers.append((x+.5,y))
                axes.append((u,0))
    pts=np.array(centers)*[rho**.5,rho**(-.5)]
    a=np.array(axes)
    d=pts[:,None]-pts[None,:]
    r2=(d*d).sum(2)
    np.fill_diagonal(r2,np.inf)
    dip=(a@a.T-3*(d*a[:,None]).sum(2)*(d*a[None,:]).sum(2)/r2)/(2*r2)**1.5
    # 一次列出每一种单根反向的整阵列能量，再减去未翻转总能量。
    states=1.-2*np.eye(len(pts))
    de=((states@dip)*states).sum(1)/2-dip.sum()/2
    return np.array(centers),de

def check():
    conditions=read('边界条件')
    sites=read('边界逐磁体')
    groups=read('边界分组')
    contrast=read('边界比较')
    assert (len(conditions),len(sites),len(groups),len(contrast))==(8,1152,48,24)
    assert len(set(r['条件'] for r in conditions))==8
    rng=np.random.default_rng(88050146)
    with np.load(D/'边界轨迹.npz',allow_pickle=False) as fi:
        assert len(fi.files)==32
        for row in conditions:
            tag=row['条件'];p=int(row['补圈数']);k=8+2*p
            fixed=int(row['外圈固定']);rho=float(row['长宽比'])
            n=int(row['轨迹数'])
            assert n==10000 and float(row['终点'])==5 and float(row['温度'])==1.6
            pos,delta=independent(k,rho)
            curr=((pos==0)|(pos==k)).any(1)
            old=((pos>=p)&(pos<=p+8)).all(1)
            act=old if fixed else np.ones(len(pos),bool)
            rates=act/(1+np.exp(delta/1.6))
            prob=rates[curr].sum()/rates.sum()
            np.testing.assert_allclose([rates.sum(),prob],[float(row['初始总速率']),float(row['当前最外沿首翻概率'])],atol=1e-11)
            rec=[a for a in sites if a['条件']==tag]
            lookup={tuple(t):i for i,t in enumerate(pos)}
            idx=np.array([lookup[float(a['横坐标格数'])+p,float(a['纵坐标格数'])+p] for a in rec])
            assert sorted(idx)==list(np.flatnonzero(old))
            np.testing.assert_allclose(delta[idx],[float(a['单翻代价']) for a in rec],atol=2e-11,rtol=1e-11)
            np.testing.assert_allclose(rates[idx],[float(a['初始速率']) for a in rec],atol=1e-12)
            norm=pos[idx]-p
            edge=((norm==0)|(norm==8)).any(1)
            horizontal=(norm[:,0]%1==.5)
            assert edge.sum()==32 and (horizontal&edge).sum()==16
            if rho==1:
                np.testing.assert_allclose([float(a['斜邻贡献']) for a in rec],np.where(edge&(p==0),6,12))
            events=fi[tag+'_count'];total=fi[tag+'_total'];first=fi[tag+'_first'];times=fi[tag+'_time']
            assert events.shape==(n,144) and first.shape==total.shape==times.shape==(n,)
            observed=first>=0
            np.testing.assert_array_equal(times<=5,observed)
            np.testing.assert_array_equal(total>0,observed)
            assert (events.sum(1)<=total).all() and int(row['有首翻轨迹数'])==observed.sum()
            if fixed or not p:np.testing.assert_array_equal(events.sum(1),total)
            np.testing.assert_allclose((events>0).mean(0),[float(a['曾翻转率']) for a in rec],atol=1e-11)
            # 借助几何坐标重新构造首事件落点的仿真编号。
            ids=np.where(pos[:,0]%1==.5,pos[:,1]*k+np.floor(pos[:,0]),
                         k*(k+1)+np.floor(pos[:,1])*(k+1)+pos[:,0]).astype(int)
            np.testing.assert_array_equal(ids[idx],[int(a['新编号']) for a in rec])
            assert np.isin(first[observed],ids[act]).all()
            assert np.isin(first,ids[curr]).sum()==int(row['当前最外沿首翻次数'])
            assert abs(np.isin(first,ids[curr]).sum()-prob*observed.sum())<5*np.sqrt(observed.sum()*prob*(1-prob))+1
            rate=rates.sum()
            mt=np.minimum(times,5)
            assert abs(mt.mean()-(1-np.exp(-5*rate))/rate)<5*mt.std(ddof=1)/np.sqrt(n)
            np.testing.assert_allclose(mt.mean(),float(row['首翻限制均时']),atol=1e-11)
            masks={'原外沿':edge,'原内部':~edge,'左右竖边':edge&~horizontal,'内部竖向':~edge&~horizontal,
                   '上下横边':edge&horizontal,'内部横向':~edge&horizontal}
            data={}
            for a in groups:
                if a['条件']!=tag:continue
                mask=masks[a['区域']]
                x=events[:,mask];one=(x>0).mean(1);data[a['区域']]=one
                vals=[delta[idx[mask]].mean(),rates[idx[mask]].mean(),rates[idx[mask]].sum()/rates.sum(),
                        one.mean(),one.std(ddof=1)/np.sqrt(n),x.mean(),(x%2).mean()]
                keys='平均单翻代价 单根初始速率 首翻概率 曾翻转率 曾翻转SE 平均次数 终点反向率'
                np.testing.assert_allclose(vals,[float(a[v]) for v in keys.split()],atol=2e-11)
                assert int(a['首翻次数'])==np.isin(first,ids[idx[mask]]).sum()
            for a in contrast:
                if a['条件']!=tag:continue
                diff=data[a['组甲']]-data[a['组乙']]
                se=diff.std(ddof=1)/np.sqrt(n)
                np.testing.assert_allclose([diff.mean(),se,diff.mean()-1.96*se,diff.mean()+1.96*se],
                                [float(a[m]) for m in ['曾翻转率甲减乙','差值SE','下限95','上限95']],atol=1e-12)
            if rho==1:
                val=np.round([100*data[a].mean() for a in ('原外沿','原内部')],2)
                np.testing.assert_allclose(val,{(0,0):[30.26,1.6],(1,0):[1.38,1.08],(1,1):[.87,1.07],(2,0):[1.07,1.06]}[p,fixed])
                if not p:
                    # 独立逐磁体指数时钟法验证首翻分布，模拟 100,000 次。
                    hits=0
                    for _ in range(100):
                        first_id=(rng.standard_exponential((1000,len(rates)))/rates).argmin(1)
                        hits+=curr[first_id].sum()
                    assert abs(hits/100000-prob)<5*np.sqrt(prob*(1-prob)/100000)
                    assert round(100*prob,2)==93.62
                    print('独立时钟首翻落在外沿',hits,'/ 100000，理论概率',round(prob,7))
                if p==1 and not fixed: assert round(100*prob,2)==91.88
            elif not p:
                np.testing.assert_allclose(np.round([100*data[a].mean() for a in ['左右竖边','内部竖向','上下横边','内部横向']],2),
                                           [61.85,56.55,46.31,48.05])
    print('边界核验通过，8 个条件共 80,000 条轨迹，1,152 条位置记录。')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('请关闭 -O 优化后再运行。')
    check()