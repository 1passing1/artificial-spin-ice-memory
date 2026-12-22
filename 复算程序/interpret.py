"""从保存的首达记录计算写入频率分界及快照对照。"""
from model import D
import numpy as np
import csv
def write(name,header,rows):
    with open(D/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
def main():
    with open(D/'hot.csv',encoding='utf-8-sig') as f:q=list(csv.DictReader(f))
    with np.load(D/'hot.npz') as z:
        x=np.array([[z[r['key']] for r in sorted(q,key=lambda r:r['word']) if float(r['gap'])==g] for g in (0.,.5)])
    assert x.shape==(2,16,6000)
    p=(x>100).mean(2)
    # 每组内等权。逐字独立地按原样本量重抽 0/1 结局，等价于二项分布抽样。
    def threshold(d):
        a=d[...,[0,15]].mean(-1);b=d[...,1:15].mean(-1)
        assert np.all(a<0) and np.all(b>0)
        return b/(b-a)
    rng=np.random.default_rng(8675)
    boot=(rng.binomial(6000,p[1],size=(10000,16))-rng.binomial(6000,p[0],size=(10000,16)))/6000
    share=threshold(p[1]-p[0]);lo,hi=np.quantile(threshold(boot),[.025,.975])
    same=p[:,[0,15]].mean(1);mix=p[:,1:15].mean(1)
    out=[]
    for w in [0.,.05,.1,share,.125,.15,.2,.25,.5,1.]:
        a,b=w*same+(1-w)*mix
        out.append([w,a,b,b-a,share,lo,hi])
    write('高温写入频率','同值字权重 无间距 加半格 差值 临界权重 下限 上限',out)
    print('同值字占比分界',share,lo,hi)
    with np.load(D/'mech0.npz') as z:
        bits=np.unpackbits(z['packed'],axis=2)
        rows=[]
        for j,t in enumerate(z['ts']):
            m=1-2*bits[:,j].mean(1)
            p=bits[:,j].mean(0)
            # 相同位置边际下的独立快照，分布恰是 144 个伯努利变量的卷积。
            v=np.ones(1)
            for u in p:v=np.convolve(v,[1-u,u])
            ind=4*np.sum(p*(1-p))/144**2
            rows.append([t,len(m),m.mean(),m.var(),ind,(m.var()-ind),np.mean(bits[:,j].sum(1)==72),v[72]])
    write('位置关联快照','时刻 轨迹数 平均重叠 模拟方差 独立方差 协方差贡献 模拟瞬时平票 独立瞬时平票',rows)
    print('同一时刻的方差和瞬时平票',rows[-1])
def interfaces():
    # 逐字计算，避免把不同写入值的边际保持率直接相乘。
    rows=[];ys={};rt=[]
    for tag in ('main','cross'):
        with open(D/(tag+'.csv'),encoding='utf-8-sig') as f:allrows=list(csv.DictReader(f))
        with np.load(D/(tag+'.npz')) as z:
            for mode in ['v4','quad']:
                q=sorted([r for r in allrows if float(r['rho'])==1 and r['mode']==mode],key=lambda x:x['word'])
                assert len(q)==16
                data=[]
                for row in q:
                    k=row['key']
                    passes=z[k+'_hit']>20
                    joint=passes.all(1);end=(z[k+'_end']>0).all(1)
                    np.testing.assert_array_equal(joint,z[k]>20)
                    assert np.all(end[joint])
                    data.append([joint.mean(),passes.mean(0).prod(),end.mean(),(end&~joint).sum()])
                arr=np.array(data);ys[tag,mode]=arr[:,0]
                rows.append([tag,mode,20000,*arr[:,:3].mean(0),int(arr[:,3].sum())])
    results=[]
    for label,terms in [('完整耦合',[('main','quad',1),('main','v4',-1)]),('关闭跨区',[('cross','quad',1),('cross','v4',-1)]),('差值变化',[('main','quad',1),('main','v4',-1),('cross','quad',-1),('cross','v4',1)])]:
        est=sum(c*ys[b,m].mean() for b,m,c in terms)
        v=sum((ys[b,m]*(1-ys[b,m])).sum()/(16**2*1249) for b,m,c in terms)
        results.append([label,est,est-1.96*np.sqrt(v),est+1.96*np.sqrt(v)])
    write('分区连续与终点','批次 布局 轨迹数 连续保持 逐字分区独立估计 终点正确 中断后恢复到正确的轨迹数',rows)
    write('跨区作用比较','条件 差 下限 上限',results)
    print('分区对照',results)

if __name__=='__main__':
    main();interfaces()

