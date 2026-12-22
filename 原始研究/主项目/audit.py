"""只读取文件。独立核对报告中的能级、首达数据、分组统计和原始压缩包。"""
import csv
from pathlib import Path
import hashlib
import zipfile
import numpy as np
folder=Path(__file__).resolve().parent
def read(name):
    with (folder/'数据'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def audit():
    original=folder/'apameaData.zip'
    assert hashlib.md5(original.read_bytes()).hexdigest()=='e2bf83356a221c7b5223ab8df614b1a9'
    with zipfile.ZipFile(original) as z:
        assert z.testzip() is None
        assert sum(name.endswith('.dat') for name in z.namelist())==685
    levels,deg=np.unique([round(float(z['能量除以D']),4) for z in read('十六态') if z['长宽比']=='1'],return_counts=True)
    np.testing.assert_allclose(levels,[-6.7071,0,.7071,5.2929])
    np.testing.assert_array_equal(deg,[2,8,4,2])
    rows=read('全参数扫描')
    assert len(rows)==2993
    for row in rows:
        predicted=(float(row['平均首翻时间'])+float(row['平均单缺陷停留时间']))/float(row['首翻后直接失效概率'])
        assert abs(predicted/float(row['平均首次失效时间'])-1)<2e-10
    for row in read('双环核验'):
        assert float(row['均值区间下限'])<float(row['精确均值'])<float(row['均值区间上限'])
    scan=read('阵列规模扫描')
    for L in [4,8,12,16,24]:
        v=[float(row['曾平票格子平均比例']) for row in scan if int(row['L'])==L]
        assert len(v)==4 and all(np.diff(v)>0)
    assert [int(q['全局首次失效轨迹数']) for q in read('阵列核验')]==[0,43]
    assert [int(q['负值中竖直数2']) for q in read('写入态稳定性')]==[14,58,134,242,554]
    traj=read('逐轨迹首达')
    assert len(traj)==40000
    obs=read('等时追踪')
    for s in read('限制平均时间'):
        r=s['长宽比']
        trials=[z for z in traj if z['长宽比']==r]
        assert len(trials)==10000
        delays=np.array([float(z['观测时长']) for z in trials])
        hit=np.array([int(z['首达事件']) for z in trials],dtype=bool)
        assert np.all(delays[~hit]==20)
        assert abs(delays.mean()-float(s['限制均值']))<1e-8
        for z in obs:
            if z['长宽比']!=r:continue
            t=float(z['时间'])
            assert (hit&(delays<=t)).sum()==int(z['全局失效次数'])
            if t in [1,5,10,15,20]:
                local=sum(int(j[f'时刻{int(t)}累计格数']) for j in trials)/(64*len(trials))
                assert abs(local-float(z['局部累计比例']))<1e-10
        print('长宽比',r,'全局首次平票累计次数',[(t,int((hit&(delays<=t)).sum())) for t in [1,5,10,15,20]])
    raw=read('Apamea分温度')
    for k,n in [('帧数',685),('有效过渡',671),('匹配',685494),('变向',33900)]:
        assert sum(int(row[k]) for row in raw)==n
    assert [int(raw[4][k]) for k in ['每端数','低组变向','高组变向']]==[17729,3322,176]
    for name,n,key in [('Apamea敏感性',70,'差下限'),('几何实测',49,'差值下限')]:
        rr=read(name)
        assert len(rr)==n and min(float(row[key]) for row in rr)>0
    print('通过校验。模拟首次平票和实验帧间净变向按各自的口径核对。')
if __name__=='__main__':
    audit()
