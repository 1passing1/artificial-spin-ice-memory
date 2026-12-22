"""共享边阵列和多磁体单环的独立校验。仅依赖 NumPy。"""

import argparse
import csv
from pathlib import Path

import numpy as np


T = 1.6
R0 = 1 / np.sqrt(2)


def geometry(kind, k, ratio):
    """生成每根磁体的中心、参考方向及每个小格的四条边。y 轴向下。"""
    a, b = np.sqrt(ratio), 1 / np.sqrt(ratio)
    edges, cells = [], []
    if kind == "array":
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
    else:
        for side in range(4):
            for h in range(k):
                u = h + .5
                edges.append([(u * a, 0, 1, 0), (k * a, u * b, 0, 1),
                              ((k - u) * a, k * b, -1, 0),
                              (0, (k - u) * b, 0, -1)][side])
    data = np.array(edges, dtype=float)
    return data[:, :2], data[:, 2:], np.array(cells, dtype=int)


def coupling(xy, axes):
    """逐块生成全偶极矩阵，E/D = −sᵀJs/2。没有截断，也没有周期镜像。"""
    n = len(xy)
    J = np.empty((n, n))
    for start in range(0, n, 96):
        ix = slice(start, start + 96)
        d = xy[None, :, :] - xy[ix, None, :]
        r = np.linalg.norm(d, axis=-1)
        r[r == 0] = np.inf
        along_i = np.einsum("ijk,ik->ij", d, axes[ix]) / r
        along_j = np.einsum("ijk,jk->ij", d, axes) / r
        J[ix] = (R0 / r)**3 * (3 * along_i * along_j - axes[ix] @ axes.T)
    np.testing.assert_allclose(J, J.T, atol=1e-13)
    np.testing.assert_array_equal(J.diagonal(), 0.)
    return J


def initial(J):
    local_field = J.sum(axis=1)
    E = -local_field.sum() / 2
    de = 2 * local_field
    rates = 1 / (1 + np.exp(de / T))
    total = rates.sum()
    return E, de.min(), de.max(), total, 1 / total, (de < 0).sum(), rates[de < 0].sum() / total


def exact_small(J):
    """枚举小系统单自旋跃迁，保留从全正到达平票之前的正多数态。"""
    n = len(J)
    ids = np.arange(2**n)
    bits = 1 << np.arange(n)
    s = 1 - 2 * ((ids[:, None] & bits) != 0).astype(int)
    E = -np.einsum("ij,ij->i", s @ J, s) / 2
    live = s.sum(axis=1) > 0
    rates = 1 / (1 + np.exp((E[ids[:, None] ^ bits] - E[:, None]) / T))
    Q = np.diag(-rates.sum(axis=1))
    Q[ids[:, None], ids[:, None] ^ bits] = rates
    A = -Q[np.ix_(live, live)]
    tau = np.linalg.solve(A, np.ones(live.sum()))
    np.testing.assert_allclose(A @ tau, 1, atol=1e-10)
    np.testing.assert_allclose(rates[0].sum(), initial(J)[3], rtol=1e-12)
    return tau[0]


def race(J, cells, size, rng, horizon):
    """每根磁体独立抽取指数时钟，逐条轨迹追踪首次平票直至观测截止。"""
    n = len(J)
    spins = np.ones((size, n), dtype=np.int16)
    fields = np.tile(J.sum(axis=1), (size, 1))
    now = np.zeros(size)
    visited = np.zeros((size, len(cells)), dtype=bool)
    global_hit = np.zeros(size, dtype=bool)
    flips = np.zeros(size, dtype=int)
    # 一根磁体仅影响与其相邻的一或两个小格。
    belongs = np.zeros((n, len(cells)), dtype=np.int16)
    belongs[cells, np.arange(len(cells))[:, None]] = 1
    local = np.full(visited.shape, 4, dtype=np.int16)
    total = np.full(size, n, dtype=np.int16)
    active = np.arange(size)
    while len(active):
        # 各时钟的均值是速率的倒数。最小值即下一次翻转的等待时间。
        waits = 1 + np.exp(2 * spins[active] * fields[active] / T)
        waits *= rng.standard_exponential(waits.shape)
        chosen = waits.argmin(axis=1)
        now[active] += waits[np.arange(len(active)), chosen]
        keep = now[active] <= horizon
        active, chosen = active[keep], chosen[keep]
        ds = -2 * spins[active, chosen]
        spins[active, chosen] *= -1
        fields[active] += ds[:, None] * J[chosen]
        local[active] += ds[:, None] * belongs[chosen]
        total[active] += ds
        visited[active] |= local[active] == 0
        global_hit[active] |= total[active] == 0
        flips[active] += 1
    np.testing.assert_array_equal(local, spins[:, cells].sum(axis=-1))
    np.testing.assert_array_equal(total, spins.sum(axis=1))
    np.testing.assert_allclose(fields[:4], spins[:4] @ J, atol=1e-10)
    return visited.mean(axis=1), global_hit, (local == 0).mean(axis=1), flips, visited.sum(axis=0)


def sample(J, cells, n, seed, horizon):
    rng = np.random.Generator(np.random.PCG64(seed))
    chunks = [race(J, cells, min(512, n - k), rng, horizon) for k in range(0, n, 512)]
    fractions, hits, ties, flips = [np.concatenate(x) for x in list(zip(*chunks))[:4]]
    counts = sum(chunk[4] for chunk in chunks)
    # 局部比例的误差以整条轨迹为独立样本。全局存留率采用 Wilson 区间。
    se = fractions.std(ddof=1) / np.sqrt(n)
    p = 1 - hits.mean()
    z = 1.96
    center = (p + z*z / (2*n)) / (1 + z*z / n)
    margin = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [fractions.mean(), se, ties.mean(), p, max(0, center - margin),
            min(1, center + margin), hits.sum(), flips.mean()], counts / n


def save(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                             for v in row])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10000, help="每组轨迹数")
    parser.add_argument("--seed", type=int, default=2026, help="第一组种子，第二组使用种子加一")
    parser.add_argument("--time", type=float, default=5, help="相对观测时间")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "数据")
    args = parser.parse_args()
    if args.n < 2 or args.seed < 0 or not np.isfinite(args.time) or args.time < 0:
        parser.error("轨迹数至少为 2，种子和观测时间需非负且有限")
    rows, checks, heat = [], [], []
    for r in (1, 2):
        for kind, sizes in [("array", [1, 4, 8, 16, 24]), ("ring", [1, 2, 4, 8, 16, 32])]:
            for k in sizes:
                xy, axes, cells = geometry(kind, k, r)
                J = coupling(xy, axes)
                n = len(J)
                val = initial(J)
                tau = exact_small(J) if n <= 8 else ""
                if kind == "array" and k == 1:
                    base = [*val, tau]
                if kind == "ring" and k == 1:
                    np.testing.assert_allclose([*val, tau], base, rtol=1e-11)
                rows.append(["阵列" if kind == "array" else "单环", k, n, n*(n-1)//2,
                             r, T, *val[:5], tau, *val[5:]])
                if kind == "array" and k == 8:
                    seed = args.seed + r - 1
                    summary, by_cell = sample(J, cells, args.n, seed, args.time)
                    checks.append([k, n, r, T, args.time, args.n, seed, *summary])
                    heat.extend([[r, T, args.time, args.n, i % k, i // k, p]
                                 for i, p in enumerate(by_cell)])
                    print(f"长宽比 {r}，局部累计比例 {summary[0]:.5%}，"
                          f"全局未失效 {summary[3]:.5%}，全局失效 {summary[6]} 条。")
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "多磁体初态.csv", "结构 L或n 磁体数 磁体对数 长宽比 T星 E除以D "
         "最小翻转代价除以D 最大翻转代价除以D 初态总速率 平均首翻时间 "
         "小系统精确平均首次失效时间 可降能单翻磁体数 首翻降能概率", rows)
    save(args.out / "阵列核验.csv", "L 磁体数 长宽比 T星 观测时间 轨迹数 PCG64种子 "
         "曾平票格子平均比例 该比例标准误 截止时平票格子平均比例 全局未失效概率 "
         "全局概率区间下限 全局概率区间上限 全局首次失效轨迹数 平均翻转次数", checks)
    save(args.out / "阵列局部平票.csv", "长宽比 T星 观测时间 轨迹数 格子列x 格子行y 曾平票概率", heat)


if __name__ == "__main__":
    main()
