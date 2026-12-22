"""Apamea 实验帧解析、空间匹配、点偶极排序和时间块重抽样。

执行 python apamea.py 即可。不下载文件，不向外发送数据。
需要 Python 3.10+、NumPy、SciPy。详见同目录 Apamea说明.md。
"""
from __future__ import annotations

import csv
import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / 'apameaData.zip'
DATA = HERE / '数据'
EXPECTED_MD5 = 'e2bf83356a221c7b5223ab8df614b1a9'
REPEATS = 5000
SEED = 8250892
# 名称、最大位移/典型间距、边缘排除宽度/典型间距、每端保留的分母、连续块长度
SCENARIOS = [
    ('main', .25, 2, 4, 10),
    ('distance_015', .15, 2, 4, 10), ('distance_035', .35, 2, 4, 10),
    ('edge_0', .25, 0, 4, 10), ('edge_1', .25, 1, 4, 10), ('edge_3', .25, 3, 4, 10),
    ('fifth', .25, 2, 5, 10), ('third', .25, 2, 3, 10),
    ('block_5', .25, 2, 4, 5), ('block_20', .25, 2, 4, 20),
]
def write_csv(name, header, rows):
    with (DATA / name).open('w', encoding='utf-8-sig', newline='') as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(rows)


@dataclass
class Frame:
    p: np.ndarray
    u: np.ndarray
    axis: np.ndarray
    near: np.ndarray
    raw: int

    @classmethod
    def parse(cls, x):
        assert x.ndim == 2 and x.shape[1] == 5 and np.isfinite(x).all()
        norm = np.linalg.norm(x[:, 2:4], axis=1)
        good = norm > 0
        p = x[good, :2]
        u = x[good, 2:4] / norm[good, None]
        u[np.abs(u) < 1e-10] = 0
        # 第五列对 180° 取模，只作轴向检查。两端方向用第三、四列区分。
        axis = x[good, 4] % 180
        assert np.allclose((np.degrees(np.arctan2(u[:, 1], u[:, 0])) - axis + 90) % 180, 90)
        assert np.allclose(u, np.sign(u) / np.linalg.norm(np.sign(u), axis=1)[:, None])
        near = cKDTree(p).query(p, k=2)[0][:, 1]
        return cls(p, u, axis, near, len(x))

def mutual(f, g, keep, next_keep):
    """只在同一无向轴内找互为最近邻。候选匹配完全不使用磁矩的正负号。"""
    dist = np.full(len(f.p), np.inf)
    flipped = np.zeros(len(f.p), dtype=bool)
    for axis in np.unique(f.axis):
        i = np.flatnonzero(keep & (f.axis == axis))
        j = np.flatnonzero(next_keep & (g.axis == axis))
        if not len(i) or not len(j):
            continue
        d, forward = cKDTree(g.p[j]).query(f.p[i])
        back = cKDTree(f.p[i]).query(g.p[j])[1]
        valid = back[forward] == np.arange(len(i))
        a, b = i[valid], j[forward[valid]]
        dist[a] = d[valid]
        flipped[a] = np.sum(f.u[a] * g.u[b], axis=1) < 0
    return dist, flipped


def flip_cost(p, u):
    """输入单位最近邻间距下的坐标、当前有向单位矢量。输出翻转后减翻转前的能量。"""
    x, y = p.T
    a, b = u.T
    out = np.zeros(len(x))
    # 每个 i 读取本帧所有 j，包括视野边缘。不把下一帧方向带入成本计算。
    for start in range(0, len(x), 96):
        i = slice(start, start + 96)
        dx = x[i, None] - x
        dy = y[i, None] - y
        r2 = dx*dx + dy*dy
        np.fill_diagonal(r2[:, start:], np.inf)
        proj_i = dx*a[i, None] + dy*b[i, None]
        proj_j = dx*a + dy*b
        dot = a[i, None]*a + b[i, None]*b
        out[i] = 2 * np.sum((3*proj_i*proj_j/r2 - dot) / (r2*np.sqrt(r2)), axis=1)
    return out


def quartiles(cost, selected, changed, divisor):
    """本帧的低端与高端各取 floor(n / divisor) 个。"""
    ids = np.flatnonzero(selected)
    ids = ids[np.argsort(cost[ids], kind='stable')]
    n = len(ids) // divisor
    if n == 0:
        return 0, 0, 0, 0., 0.
    lo, hi = ids[:n], ids[-n:]
    return n, int(changed[lo].sum()), int(changed[hi].sum()), float(cost[lo].mean()), float(cost[hi].mean())


def stats(rows, block, temperature):
    # 以一整个温度序列为单位，连续循环块重抽，保留帧内全部空间相关。
    # 重复影像对应的过渡占一行全零计数，便于保留原始文件编号。
    obs = np.array([a[:3] for a in rows], dtype=np.int64)
    n, left, right = map(int, obs.sum(axis=0))
    rng = np.random.default_rng(SEED + temperature + 1000*block)
    k = len(obs)
    starts = rng.integers(0, k, size=(REPEATS, (k + block - 1)//block))
    indices = ((starts[:, :, None] + np.arange(block)) % k).reshape(REPEATS, -1)[:, :k]
    sizes, low_counts, high_counts = obs[indices].sum(axis=1).T
    assert n > 0 and np.all(sizes > 0)
    lo, hi = np.quantile((low_counts - high_counts)/sizes, [.025, .975])
    return dict(n=n, low=left/n, high=right/n, diff=(left-right)/n,
                lo=float(lo), hi=float(hi), lowCount=left, highCount=right)


def analyse(z, T, each, summary, robust):
    paths = sorted(m for m in z.namelist() if m.startswith(f'{T}K/'))
    assert paths == [f'{T}K/coordinates_{i:03d}.dat' for i in range(len(paths))]
    rows = [np.loadtxt(z.open(f)) for f in paths]
    skip = [i for i, (x, y) in enumerate(zip(rows, rows[1:])) if np.array_equal(x, y)]
    files = [Frame.parse(x) for x in rows]
    d = float(np.median(np.concatenate([f.near for f in files])))
    cut = .25*d
    # 可疑的短间距对会造成 r^-3 发散，两端都不参与匹配与点偶极估计。
    keep = [f.near >= .55*d for f in files]
    raw = sum(f.raw for f in files)
    arrows = sum(len(f.p) for f in files)
    valid = sum(int(m.sum()) for m in keep)
    result = dict(T=T, skip=skip, raw=raw, arrows=arrows, valid=valid,
                  matched=0, changed=0, spacing=d, cut=cut)
    sets = {s[0]: [] for s in SCENARIOS}
    available = 0
    for i, f in enumerate(files):
        if i == len(files)-1 or i in skip:
            reason = '末帧' if i == len(files)-1 else '相邻数据相同'
            each.append([T, i, reason, f.raw, len(f.p), int(keep[i].sum()), 0, 0, '', '', '', '', '', '', ''])
            if i in skip:
                for series in sets.values():
                    series.append((0, 0, 0, 0., 0.))
            continue
        available += int(keep[i].sum())
        dist, changed = mutual(f, files[i+1], keep[i], keep[i+1])
        match = dist <= cut
        result['matched'] += int(match.sum())
        result['changed'] += int(changed[match].sum())
        cost = np.full(len(f.p), np.nan)
        cost[keep[i]] = flip_cost(f.p[keep[i]]/d, f.u[keep[i]])
        lower, upper = np.quantile(f.p[keep[i]], [.01, .99], axis=0)
        edge = np.minimum(f.p-lower, upper-f.p).min(axis=1) / d
        for name, distance, margin, divisor, _ in SCENARIOS:
            include = dist <= d*distance
            if margin:
                include &= edge >= margin
            sets[name].append(quartiles(cost, include, changed, divisor))
        n, a, b, ca, cb = sets['main'][-1]
        each.append([T, i, '有效', f.raw, len(f.p), int(keep[i].sum()), int(match.sum()),
                     int(changed[match].sum()), float(np.median(dist[match])), int((match & (edge >= 2)).sum()),
                     n, a, b, ca, cb])
    result['rate'] = result['changed']/result['matched']
    result['available'] = available
    for name, distance, margin, divisor, block in SCENARIOS:
        s = stats(sets[name], block, T)
        if name == 'main':
            result.update(s)
        robust.append([T, name, distance, margin, divisor, block, *s.values()])
    summary.append([T, len(files), len(skip), len(files)-len(skip)-1, raw, arrows, valid,
                    d, cut, available, result['matched'], result['changed'], result['rate'],
                    *(result[key] for key in ('n','low','high','diff','lo','hi','lowCount','highCount'))])
    print(T, 'K', {k: v for k, v in result.items()}, flush=True)
    return result


def self_test():
    # 独立标量方式对小构型和跨分块位置做全对求和，逐根改变向量后比较能量差。
    rng = np.random.default_rng(2026)
    p = np.column_stack((np.arange(101), rng.uniform(-1, 1, 101)))
    u = rng.normal(size=(len(p), 2))
    u /= np.linalg.norm(u, axis=1)[:, None]

    def energy(v):
        d = p[:, None, :] - p[None, :, :]
        i, j = np.triu_indices(len(p), k=1)
        r = np.linalg.norm(d[i, j], axis=1)
        e = d[i, j] / r[:, None]
        return (((v[i]*v[j]).sum(1) - 3*(v[i]*e).sum(1)*(v[j]*e).sum(1))/r**3).sum()

    de = flip_cost(p, u)
    for k in (0, 12, 95, 96, 99, 100):
        v = u.copy()
        v[k] *= -1
        assert np.isclose(de[k], energy(v) - energy(u), rtol=1e-11, atol=1e-11)
    assert np.allclose(de, flip_cost(p, -u))
    assert np.allclose(de, flip_cost(p[:, ::-1], u[:, ::-1]))


def main():
    self_test()
    assert hashlib.md5(ARCHIVE.read_bytes()).hexdigest() == EXPECTED_MD5
    DATA.mkdir(exist_ok=True)
    each, summary, robust = [], [], []
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        measured = [analyse(z, T, each, summary, robust) for T in range(250, 311, 10)]
    assert len(each) == 685 and sum(row[2] == '有效' for row in each) == 671
    write_csv('Apamea逐帧.csv', ['温度_K','帧号_从零开始','过渡状态','原始行','非零箭头','几何有效',
              '匹配','变向','位移中位数','内部匹配','每端数','低组变向','高组变向','低组平均代价','高组平均代价'], each)
    outcomes = ['每端数','低组变向比例','高组变向比例','比例差','差下限','差上限','低组变向','高组变向']
    write_csv('Apamea分温度.csv', ['温度_K','帧数','相邻重复','有效过渡','原始行','非零箭头','几何有效',
              '间距中位数','位移阈值','候选起点','匹配','变向','匹配变向比例', *outcomes], summary)
    write_csv('Apamea敏感性.csv', ['温度_K','方案','位移上限_间距','边缘排除_间距','分组分母','时间块长',*outcomes], robust)
    print("Verified",len(each),"frames")

if __name__ == '__main__':
    main()
