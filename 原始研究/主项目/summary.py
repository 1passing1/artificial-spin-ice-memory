"""汇总已有 CSV，以 0–1 比例表示结果。"""
from pathlib import Path
import csv
base=Path(__file__).resolve().parent
def rows(name):
    with (base/'数据'/f'{name}.csv').open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

a=rows('Apamea分温度')
b=[r for r in rows('Apamea同位置时间对照') if r['方案']=='逐帧位置']
c=[r for r in rows('Apamea连续保持') if int(r['有效过渡步数'])==10]
d=[r for r in rows('几何实测') if r['方案']=='主分析']
assert len(a)==len(b)==len(c)==len(d)==7
assert sum(int(r['匹配']) for r in a)==685494
assert sum(int(r['变向']) for r in a)==33900
assert sum(int(r['有效过渡']) for r in a)==671
assert sum(int(r['帧数']) for r in a)==685
assert sum(int(r['窗口数']) for r in c)==62
assert all(float(r['差下限'])>0 for r in rows('Apamea敏感性'))
assert all(float(r['差值下限'])>0 for r in rows('几何实测'))
assert all(float(r['高减低差值'])>0 for r in rows('Apamea不重叠窗口'))
assert all(float(r['差下限'])>0 for r in rows('Apamea同位置时间对照'))
with (base/'实测结果汇总.csv').open('w',encoding='utf-8-sig',newline='') as f:
    out=csv.writer(f)
    out.writerow('温度_K 有效帧对数 磁铁观测匹配数 净变向数 2与2对_低能关系破坏率 3与3对_低能关系破坏率 两类差 关系破坏率差95下限 关系破坏率差95上限 低代价组_下一帧变向率 高代价组_下一帧变向率 同位置比较位置数 同位置低代价时段_变向率 同位置高代价时段_变向率 窗口数 每组十步起点数 低代价组_连续十步保持率 高代价组_连续十步保持率 十步保持率差_高减低'.split())
    for x,y,z,l in zip(a,b,c,d):
        assert x['温度_K']==y['温度_K']==z['温度_K']==l['温度_K']
        row=[x['温度_K'],x['有效过渡'],x['匹配'],x['变向'],
             l['分层破坏比例_2与2'],l['分层破坏比例_3与3'],l['差值_前者减后者'],l['差值下限'],l['差值上限'],
             x['低组变向比例'],x['高组变向比例'],y['参与比较的内部位置数'],y['低组变向率'],y['高组变向率'],
             z['窗口数'],z['每组起点数'],z['低代价组保持比例'],z['高代价组保持比例'],z['高减低差值']]
        out.writerow(row)
        print(x['温度_K'],*[f'{100*float(row[i]):.2f}%' for i in (4,5,9,10,12,13,16,17)])

