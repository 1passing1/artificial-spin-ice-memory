from __future__ import annotations
import csv, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '双位实验结果.csv'
T = 1.6
R0 = 1 / np.sqrt(2)


def geometry(k=8, ratio=2.0):
    a, b = np.sqrt(ratio), 1 / np.sqrt(ratio)
    edges, cells = [], []
    for y in range(k + 1):
        for x in range(k):
            edges.append(((x + .5) * a, y * b, (-1)**(x + y), 0))
    offset = len(edges)
    for y in range(k):
        for x in range(k + 1):
            edges.append((x * a, (y + .5) * b, 0, -(-1)**(x + y)))
    for y in range(k):
        for x in range(k):
            top = y * k + x
            left = offset + y * (k + 1) + x
            cells.append([top, left + 1, top + k, left])
    data = np.asarray(edges, dtype=float)
    return data[:, :2], data[:, 2:], np.asarray(cells, dtype=int)


def coupling(xy, axes):
    n = len(xy); J = np.empty((n, n))
    for start in range(0, n, 96):
        ix = slice(start, start + 96)
        d = xy[None, :, :] - xy[ix, None, :]
        r = np.linalg.norm(d, axis=-1); r[r == 0] = np.inf
        ai = np.einsum('ijk,ik->ij', d, axes[ix]) / r
        aj = np.einsum('ijk,jk->ij', d, axes) / r
        J[ix] = (R0 / r)**3 * (3 * ai * aj - axes[ix] @ axes.T)
    np.testing.assert_allclose(J, J.T, atol=1e-13)
    np.testing.assert_array_equal(J.diagonal(), 0.)
    return J


def region_masks(xy, k=8):
    # x coordinate separates left and right 4-column regions.
    xmid = (xy[:, 0].min() + xy[:, 0].max()) / 2
    left = xy[:, 0] < xmid
    right = ~left
    # Every boundary magnetic island is assigned by its own center exactly once.
    assert left.sum() + right.sum() == len(xy)
    return left, right


def run(J, cells, left, right, init, rng, ntraj=2000, horizon=20.0):
    n = len(J); nc = len(cells)
    spins = np.tile(init, (ntraj, 1)).astype(np.int8)
    fields = spins @ J.T
    now = np.zeros(ntraj)
    alive = np.ones(ntraj, dtype=bool)
    hit_left = np.full(ntraj, np.nan); hit_right = np.full(ntraj, np.nan); hit_word = np.full(ntraj, np.nan)
    flips = np.zeros(ntraj, dtype=int)
    while alive.any():
        ids = np.flatnonzero(alive)
        waits = 1 + np.exp(2 * spins[ids] * fields[ids] / T)
        dt = rng.standard_exponential(waits.shape) * waits
        chosen = dt.argmin(axis=1)
        now[ids] += dt[np.arange(len(ids)), chosen]
        keep = now[ids] <= horizon
        ids2, chosen2 = ids[keep], chosen[keep]
        if len(ids2) == 0:
            alive[ids] = False; continue
        ds = -2 * spins[ids2, chosen2]
        spins[ids2, chosen2] *= -1
        fields[ids2] += ds[:, None] * J[chosen2]
        flips[ids2] += 1
        lsum = spins[ids2][:, left].sum(axis=1)
        rsum = spins[ids2][:, right].sum(axis=1)
        first_l = np.isnan(hit_left[ids2]) & (lsum == 0)
        first_r = np.isnan(hit_right[ids2]) & (rsum == 0)
        hit_left[ids2[first_l]] = now[ids2[first_l]]
        hit_right[ids2[first_r]] = now[ids2[first_r]]
        both = np.isnan(hit_word[ids2]) & (~np.isnan(hit_left[ids2])) & (~np.isnan(hit_right[ids2]))
        hit_word[ids2[both]] = now[ids2[both]]
        alive[ids] = now[ids] <= horizon
    # A region is considered failed when its majority margin reaches zero.
    return hit_left, hit_right, hit_word, flips


def main():
    xy, axes, cells = geometry()
    J = coupling(xy, axes)
    left, right = region_masks(xy)
    # The original all-plus state is the reference writing state.
    ref = np.ones(len(J), dtype=np.int8)
    # Four logical words: reverse left and/or right half.
    cases = {'00': (1, 1), '01': (1, -1), '10': (-1, 1), '11': (-1, -1)}
    rng = np.random.Generator(np.random.PCG64(20261220))
    result = []
    for word, (a, b) in cases.items():
        init = ref.copy(); init[left] *= a; init[right] *= b
        # Match logical state to its own majority sign, not a fixed + sign.
        target_l, target_r = int(np.sign(init[left].sum())), int(np.sign(init[right].sum()))
        hl, hr, hw, flips = run(J, cells, left, right, init, rng)
        # Numerical event times are NaN when not observed and therefore right-censored.
        result.append({
            '字': word, '样本数': len(hl), '左区磁体数': int(left.sum()), '右区磁体数': int(right.sum()),
            '左区目标多数': target_l, '右区目标多数': target_r,
            '左区20内失效数': int(np.isfinite(hl).sum()), '右区20内失效数': int(np.isfinite(hr).sum()),
            '整字20内失效数': int(np.isfinite(hw).sum()),
            '左区20内失效比例': float(np.isfinite(hl).mean()), '右区20内失效比例': float(np.isfinite(hr).mean()),
            '整字20内失效比例': float(np.isfinite(hw).mean()), '平均翻转次数': float(flips.mean()),
            '左区中位首失效时间': float(np.nanmedian(hl)) if np.isfinite(hl).any() else '',
            '右区中位首失效时间': float(np.nanmedian(hr)) if np.isfinite(hr).any() else '',
            '整字中位首失效时间': float(np.nanmedian(hw)) if np.isfinite(hw).any() else '',
        })
    with OUT.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=result[0].keys()); w.writeheader(); w.writerows(result)
    print('磁体数', len(J), '左区', int(left.sum()), '右区', int(right.sum()))
    for r in result:
        print(r['字'], '左', f"{r['左区20内失效比例']:.3f}", '右', f"{r['右区20内失效比例']:.3f}", '整字', f"{r['整字20内失效比例']:.3f}")

if __name__ == '__main__':
    main()
