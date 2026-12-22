"""同一温度下比较不同近邻连接数的偶极对。仅计算结果，不生成展示文件。"""
import hashlib
import zipfile
import numpy as np
from scipy.spatial import cKDTree
from apamea import ARCHIVE, DATA, EXPECTED_MD5, Frame, write_csv


def link(f, g, valid_f, valid_g, d):
    """不使用磁矩正负号，只用轴向和坐标建立互为最近邻的匹配。"""
    idx = np.full(len(f.p), -1, dtype=int)
    for angle in (45, 135):
        a = np.flatnonzero(valid_f & (f.axis == angle))
        b = np.flatnonzero(valid_g & (g.axis == angle))
        dist, nxt = cKDTree(g.p[b]).query(f.p[a])
        back = cKDTree(f.p[a]).query(g.p[b])[1]
        ok = (back[nxt] == np.arange(len(a))) & (dist <= .25*d)
        idx[a[ok]] = b[nxt[ok]]
    return idx


def edges(p, axis, valid, cutoff):
    i, j = cKDTree(p).query_pairs(cutoff, output_type='ndarray').T
    v = p[j] - p[i]
    dist = np.linalg.norm(v, axis=1)
    keep = (valid[i] & valid[j] & (dist >= .75)
            & (np.abs(axis[i]-axis[j]) == 90)
            & (np.max(np.abs(v), axis=1) >= dist*np.cos(np.radians(15))))
    return i[keep], j[keep], dist[keep], v[keep]/dist[keep, None]


def track(z, t):
    raw = [np.loadtxt(z.open(s)) for s in sorted(z.namelist()) if s.startswith(f'{t}K/')]
    use = np.array([not np.array_equal(a, b) for a, b in zip(raw, raw[1:])])
    frames = [Frame.parse(x) for x in raw]
    d = np.median(np.hstack([f.near for f in frames]))
    valid = [(f.near >= .55*d) & np.isin(f.axis, [45, 135]) for f in frames]
    ids = np.flatnonzero(valid[0])[None, :]
    for k, (f, g) in enumerate(zip(frames, frames[1:])):
        nxt = link(f, g, valid[k], valid[k+1], d)[ids[-1]]
        ids = np.vstack([ids, nxt])[:, nxt >= 0]
    assert all(len(np.unique(x)) == len(x) for x in ids)
    p = np.array([f.p[j]/d for f, j in zip(frames, ids)])
    u = np.array([f.u[j] for f, j in zip(frames, ids)])
    inside = np.ones(ids.shape[1], dtype=bool)
    for k, f in enumerate(frames):
        lo, hi = np.quantile(f.p[valid[k]]/d, [.01,.99], axis=0)
        inside &= np.minimum(p[k]-lo, hi-p[k]).min(axis=1) >= 2
    # 固定每个位置和偶极对，避免识别坐标随磁矩方向轻微变化而改变几何分组。
    geom = np.median(p, axis=0)
    axis = frames[0].axis[ids[0]]
    assert all(np.array_equal(f.axis[j], axis) for f, j in zip(frames, ids))
    return frames, ids, valid, d, geom, axis, inside, u, use


def pair_data(data, cutoff):
    frames, ids, valid, d, geom, axis, inside, u, use = data
    counts = []
    for f, keep, ix in zip(frames, valid, ids):
        # 计算邻接数时保留所有可用邻居，包括没能全程追踪的磁铁。
        a, b, _, _ = edges(f.p/d, f.axis, keep, cutoff)
        counts.append(np.bincount(np.r_[a,b], minlength=len(f.p))[ix])
    n = np.array(counts)
    z = 2*(np.mean(n == 2, axis=0) >= .90) + 3*(np.mean(n == 3, axis=0) >= .90)
    i, j, r, e = edges(geom, axis, inside & (z > 0), cutoff)
    # 能量只用于判定每对是否处于较低的两体能态，不用它选择几何分组。
    v = (u[:,i] * u[:,j]).sum(2) - 3*(u[:,i] * e).sum(2)*(u[:,j] * e).sum(2)
    assert np.min(np.abs(v)) > .1
    sat = v < 0
    flip = (u[1:]*u[:-1]).sum(2) < 0
    assert np.array_equal(sat[1:] != sat[:-1], flip[:,i] ^ flip[:,j])
    return z[i]+z[j], (np.abs(e[:,0]) > .7).astype(int), r, sat[:-1], sat[:-1] & ~sat[1:], use


def examine(t, title, pairs, width=.05, orientation=None, block=10):
    kind, horiz, r, sat, broken, use = pairs
    mask = np.ones(len(r), dtype=bool) if orientation is None else horiz == orientation
    # 每一帧，按近邻连线方向与距离分层。只比较两类都有已满足对的层。
    group = 1000*horiz + np.floor(r/width).astype(int)
    numerator = np.zeros((2, len(use)))
    denom = np.zeros(len(use))
    for g in np.unique(group[mask]):
        keep = mask & (group == g)
        take = [(kind == k) & keep for k in (4, 6)]
        active = np.array([sat[:,idx].sum(1) for idx in take])
        lost = np.array([broken[:,idx].sum(1) for idx in take])
        w = active.min(axis=0)*use
        numerator += w * lost / np.maximum(1, active)
        denom += w
    assert denom.sum() > 0
    rates = numerator.sum(axis=1)/denom.sum()
    raw = []
    for k in (4, 5, 6):
        chosen = mask & (kind == k)
        n = int(chosen.sum())
        ok = int(sat[use][:, chosen].sum())
        loss = int(broken[use][:, chosen].sum())
        raw.extend([n, ok, loss, ok/(n*use.sum()), loss/ok])
    rng = np.random.default_rng(412350+t)
    m = len(use)
    starts = rng.integers(m, size=(5000, (m+block-1)//block))
    ids = ((starts[:,:,None] + np.arange(block)) % m).reshape(5000,-1)[:,:m]
    boot = (numerator[0]-numerator[1])[ids].sum(1) / denom[ids].sum(1)
    lo, hi = np.quantile(boot, [.025,.975])
    return [t, title, use.sum(), *raw, int(denom.sum()), *rates, rates[0]-rates[1], lo, hi]


def main():
    assert hashlib.md5(ARCHIVE.read_bytes()).hexdigest() == EXPECTED_MD5
    out = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for t in range(250,311,10):
            data = track(z, t)
            pairs = pair_data(data, 1.25)
            out.extend([examine(t,'主分析',pairs), examine(t,'水平连线',pairs,orientation=1),
                        examine(t,'垂直连线',pairs,orientation=0), examine(t,'间距箱宽0.025',pairs,width=.025),
                        examine(t,'时间块长20',pairs,block=20)])
            for c in (1.20, 1.30):
                out.append(examine(t, f'近邻上限{c:.2f}', pair_data(data,c)))
            print(t, 'K', np.round(out[-7][-6:], 5), flush=True)
    head = ['温度_K','方案','有效帧对']
    for label in ['2与2', '2与3', '3与3']:
        head.extend([label+'_'+k for k in ['空间对数','满足观测数','破坏观测数','满足比例','满足后破坏比例']])
    head += ['分层共同权重','分层破坏比例_2与2','分层破坏比例_3与3','差值_前者减后者','差值下限','差值上限']
    DATA.mkdir(exist_ok=True)
    write_csv('几何实测.csv', head, out)


if __name__ == '__main__':
    main()
