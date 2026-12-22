"""逐条复现早期双位、跨区对照和四位实验。历史双位的 hit_word 是交集，报告取并集。"""
from pathlib import Path
import csv, sys, importlib.util
import numpy as np
R=Path(__file__).resolve().parents[1]
D=R/'研究数据'
B=R/'原始研究'/'拓展'
sys.path.insert(0,str(B))
import two_bit_experiment as base, two_bit_crosstalk_controls as ctrl
spec=importlib.util.spec_from_file_location("original4",B/'多位存储_真实模拟.py')
multi=importlib.util.module_from_spec(spec);spec.loader.exec_module(multi)
def rows(name):
    with open(B/name,encoding='utf-8-sig') as f: return list(csv.reader(f))[1:]
def go():
    records=[];raw={}
    def record(tag,w,arr,seed,flips):
        times=np.where(np.isfinite(arr),arr,np.inf)
        key='g%d'%len(records)
        raw[key]=times
        tau=times.min(axis=1)
        n=len(tau); ev=np.isfinite(tau)
        assert n==2000 and (tau[ev]<=20).all()
        med=np.sort(tau)[(n-1)//2]
        records.append([tag,w,key,seed,n,ev.sum(),ev.mean(),np.minimum(tau,20).mean(),med,*[int((tau<=t).sum()) for t in (1,5,10,15,20)],flips.mean(),np.isfinite(times).all(axis=1).sum()])
        print(*records[-1],flush=True)
    xy,axes,cells=base.geometry();J=base.coupling(xy,axes);l,r=base.region_masks(xy)
    rng=np.random.default_rng(20261220)
    for row in rows('双位实验结果.csv'):
        w=row[0];init=np.where(l,int(row[4]),int(row[5])).astype(np.int8)
        hl,hr,hw,f=base.run(J,cells,l,r,init,rng)
        np.testing.assert_allclose(hw,np.maximum(hl,hr),equal_nan=True)
        assert [np.isfinite(x).sum() for x in [hl,hr,hw]]==list(map(int,row[6:9]))
        assert np.isfinite(np.fmin(hl,hr)).sum()==int(row[6])+int(row[7])-int(row[8])
        np.testing.assert_allclose(f.mean(),float(row[12]))
        record('双位主实验',w,np.stack([hl,hr],1),20261220,f)
    for k,row in enumerate(rows('双位串扰对照结果.csv')):
        ci,wi=divmod(k,4);seed=ctrl.SEED+100*ci+wi
        xy,axes,_=ctrl.geometry(gap=float(ci==2));J=ctrl.coupling(xy,axes);l,r=ctrl.masks(xy)
        if ci==1:J=ctrl.remove_cross_block(J,l,r)
        init=np.where(l,1-2*int(row[1][0]),1-2*int(row[1][1])).astype(np.int8)
        hl,hr,hw,f=ctrl.run(J,l,r,init,np.random.default_rng(seed))
        np.testing.assert_allclose(hw,np.maximum(hl,hr),equal_nan=True)
        assert [np.isfinite(x).sum() for x in [hl,hr,hw]]==list(map(int,row[5:8]))
        assert np.isfinite(np.fmin(hl,hr)).sum()==int(row[5])+int(row[6])-int(row[7])
        np.testing.assert_allclose(f.mean(),float(row[-1]))
        record(row[0],row[1],np.stack([hl,hr],1),seed,f)
    xy,axes=multi.geom();J=multi.coup(xy,axes);ms=multi.masks(xy)
    rng=np.random.default_rng(multi.SEED)
    for row in rows('多位存储_真实模拟结果.csv'):
        init=np.ones(len(J),np.int8)
        for bit,m in zip(row[0],ms):init[m]*=1-2*int(bit)
        arr,f=multi.run(J,ms,init,rng)
        assert int(np.isfinite(arr).any(axis=1).sum())==int(row[4])
        assert [int(e) for e in np.isfinite(arr).sum(axis=0)]==[int(row[i]) for i in [7,10,13,16]]
        np.testing.assert_allclose(f.mean(),float(row[3]))
        record('四位主实验',row[0],arr,multi.SEED,f)
    assert [sum(int(t[5]) for t in records[i:i+4]) for i in (0,4,8,12)]==[7863,7865,7889,7898]
    assert sum(x[5] for x in records[16:])==31999
    np.savez_compressed(D/'历史分区首达.npz',**raw)
    with open(D/'历史分区复核.csv','w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow('条件 写入字 数组键 种子 轨迹数 至少一区中断数 中断率 限制平均时间 中位首达时间 t1 t5 t10 t15 t20 平均翻转次数 所有区均曾中断数'.split());wr.writerows(records)
if __name__=='__main__':go()

