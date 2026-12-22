from __future__ import annotations
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '双位串扰对照结果.csv'
T = 1.6
R0 = 1 / np.sqrt(2)
NTRAJ = 2000
HORIZON = 20.0
SEED = 20261221


def geometry(k=8, ratio=2.0, gap=0.0):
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
    if gap:
        # Shift islands whose centers are strictly to the right of the midline.
        # This is an explicit geometry control; it changes cross-boundary distances.
        mid = 4 * a
        data[data[:, 0] >= mid, 0] += gap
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
    np.testing.assert_allclose(J, J.T, atol=1e-12)
    np.testing.assert_array_equal(J.diagonal(), 0.)
    return J


def masks(xy):
    # Keep the original x=4a partition after applying a gap shift.
    # The right half moves right, so the fixed original boundary remains valid.
    mid = 4 * np.sqrt(2.0)
    left = xy[:, 0] < mid
    right = ~left
    assert int(left.sum()) == 68 and int(right.sum()) == 76
    return left, right


def remove_cross_block(J, left, right):
    J = J.copy()
    J[np.ix_(left, right)] = 0.0
    J[np.ix_(right, left)] = 0.0
    return J


def run(J, left, right, init, rng):
    n = len(J)
    spins = np.tile(init, (NTRAJ, 1)).astype(np.int8)
    fields = spins @ J.T
    now = np.zeros(NTRAJ)
    alive = np.ones(NTRAJ, dtype=bool)
    hit_left = np.full(NTRAJ, np.nan); hit_right = np.full(NTRAJ, np.nan); hit_word = np.full(NTRAJ, np.nan)
    flips = np.zeros(NTRAJ, dtype=np.int32)
    while alive.any():
        ids = np.flatnonzero(alive)
        waits = 1.0 + np.exp(2.0 * spins[ids] * fields[ids] / T)
        dt = rng.standard_exponential(waits.shape) * waits
        chosen = dt.argmin(axis=1)
        now[ids] += dt[np.arange(len(ids)), chosen]
        keep = now[ids] <= HORIZON
        ids2, chosen2 = ids[keep], chosen[keep]
        if len(ids2) == 0:
            alive[ids] = False
            continue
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
        alive[ids] = now[ids] <= HORIZON
    return hit_left, hit_right, hit_word, flips


def summary(condition, word, hl, hr, hw, flips):
    finite = lambda x: np.isfinite(x)
    return {
        '条件': condition, '写入字': word, '轨迹数': NTRAJ, 'T星': T, '观察截止': HORIZON,
        '左区失效数': int(finite(hl).sum()), '右区失效数': int(finite(hr).sum()), '整字失效数': int(finite(hw).sum()),
        '左区失效比例': float(finite(hl).mean()), '右区失效比例': float(finite(hr).mean()), '整字失效比例': float(finite(hw).mean()),
        '左区中位首失效时间': float(np.nanmedian(hl)), '右区中位首失效时间': float(np.nanmedian(hr)), '整字中位首失效时间': float(np.nanmedian(hw)),
        '平均翻转次数': float(flips.mean()),
    }


def main():
    cases = {'00': (1, 1), '01': (1, -1), '10': (-1, 1), '11': (-1, -1)}
    controls = [
        ('完整耦合', 0.0, False),
        ('关闭跨区耦合', 0.0, True),
        ('几何隔离带gap=1.0', 1.0, False),
    ]
    rows = []
    for ci, (condition, gap, decouple) in enumerate(controls):
        xy, axes, _ = geometry(gap=gap)
        left, right = masks(xy)
        J = coupling(xy, axes)
        if decouple:
            J = remove_cross_block(J, left, right)
        ref = np.ones(len(J), dtype=np.int8)
        for wi, (word, (a, b)) in enumerate(cases.items()):
            init = ref.copy(); init[left] *= a; init[right] *= b
            rng = np.random.Generator(np.random.PCG64(SEED + ci * 100 + wi))
            hl, hr, hw, flips = run(J, left, right, init, rng)
            rows.append(summary(condition, word, hl, hr, hw, flips))
            print(condition, word, f"整字={rows[-1]['整字失效比例']:.3f}")
    with OUT.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f'写入 {OUT}')


if __name__ == '__main__':
    main()
