"""补充实验。对写入态做单翻能量检验，并改变窗口和约化温度。"""
import numpy as np
from pathlib import Path
import large_verify as sim
from time import perf_counter
OUT = Path(__file__).resolve().parent/'数据'

def get(L, r):
    xy, axis, cells = sim.geometry('array', L, r)
    return sim.coupling(xy, axis), cells

def local_test(L, r):
    J, _ = get(L,r)
    de = 2*J.sum(axis=1)
    i = int(de.argmin())
    s = np.ones(len(J))
    s[i] = -1
    np.testing.assert_allclose(de[i], (J.sum()-np.sum((s[:,None]*J)*s[None,:]))/2, atol=5e-9)
    return de.min(), int((de<0).sum()), int((de[L*(L+1):]<0).sum())

def main():
    OUT.mkdir(exist_ok=True)
    ks = []
    for L in [4,8,12,16,24]:
        lo, hi = 1.4, 1.5
        assert local_test(L,lo)[0]>0 and local_test(L,hi)[0]<0
        for _ in range(28):
            mid = (lo+hi)/2
            if local_test(L,mid)[0]>0: lo=mid
            else: hi=mid
        root = (lo+hi)/2
        vals = [local_test(L,r) for r in [1,1.4,1.5,2]]
        ks.append([L,root,hi-lo]+[v[0] for v in vals]+[v[1] for v in vals]+[vals[-1][2]])
        print(L,root,vals,flush=True)
    sim.save(OUT/'写入态稳定性.csv','L 变号位置 区间宽度 最小代价1 最小代价1.4 最小代价1.5 最小代价2 负值数1 负值数1.4 负值数1.5 负值数2 负值中竖直数2',ks)
    curve=[]
    for r in np.linspace(1,2,101):
        J,_=get(8,r)
        _,mn,mx,tot,first,count,prob=sim.initial(J)
        curve.append([r,mn,mx,tot,first,count,prob])
    sim.save(OUT/'写入态连续扫描.csv','长宽比 最小代价 最大代价 总速率 首翻时间 可降能磁铁数 降能首翻概率',curve)
    trials = []
    for it,(temp,end) in enumerate([(1.2,5),(1.6,1),(1.6,5),(1.6,20),(2,5)]):
        sim.T = temp
        for j,r in enumerate([1,1.4,1.5,2]):
            J,cells = get(8,r)
            n, seed = 2000, 101600+it*10+j
            stats, _ = sim.sample(J,cells,n,seed,end)
            trials.append([8,temp,end,r,n,seed,*stats])
            print(temp,end,r,stats[0],stats[2],stats[6],flush=True)
    sim.save(OUT/'温度与观察期.csv','L T星 观察期 长宽比 轨迹数 种子 曾平票格子平均比例 标准误 截止平票比例 全局存留率 全局存留下限 全局存留上限 全局失效数 平均翻转次数',trials)
if __name__ == '__main__':
    main()
