"""用完整状态空间和独立指数时钟核对孤立磁环的首次失效时间。依赖 NumPy。"""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np


# 位序固定为上、右、下、左。第 i 位等于 1 表示该磁矩沿逆时针方向。
SIDES = "上右下左"
STATES = np.arange(16)
BITS = 1 << np.arange(4)
SPINS = 1 - 2 * ((STATES[:, None] & BITS) > 0).astype(int)
M = SPINS.mean(axis=1)
LIVE = M != 0
NEIGHBORS = STATES[:, None] ^ BITS
R0 = 1 / np.sqrt(2)


def geometry(r):
    """面积为 1，x 向右、y 向上。由偶极张量独立构造 4×4 耦合矩阵。"""
    a, b = np.sqrt(r), 1 / np.sqrt(r)
    xy = np.array([[0, b], [a, 0], [0, -b], [-a, 0]]) / 2
    axes = np.array([[1, 0], [0, -1], [-1, 0], [0, 1]])
    coupling = np.zeros((4, 4))
    pairs = []
    for i, j in combinations(range(4), 2):
        dr = xy[j] - xy[i]
        distance = np.linalg.norm(dr)
        u = dr / distance
        tensor = (3 * np.outer(u, u) - np.eye(2)) * (R0 / distance) ** 3
        J = axes[i] @ tensor @ axes[j]
        coupling[i, j] = coupling[j, i] = J
        angles = np.degrees(np.arccos(np.clip(axes[[i, j]] @ u, -1, 1)))
        pairs.append([r, SIDES[i], SIDES[j], distance, distance / R0, *angles, J])
    # 同一对在对称矩阵里出现两次。下式以 D 为能量单位。
    energy = -0.5 * np.sum((SPINS @ coupling) * SPINS, axis=1)
    return energy, pairs


def chain(energy, temp):
    """先生成 16×16 行生成矩阵，再将平票态设为吸收态。"""
    de = energy[NEIGHBORS] - energy[:, None]
    rates = 1 / (1 + np.exp(de / temp))
    full = np.zeros((16, 16))
    full[STATES[:, None], NEIGHBORS] = rates
    np.fill_diagonal(full, -rates.sum(axis=1))
    # 完整动力学满足细致平衡。施加吸收边界后不能再用此条件。
    reverse = rates[NEIGHBORS, np.arange(4)]
    if np.max(np.abs(np.log(rates / reverse) + de / temp)) > 2e-13:
        raise ArithmeticError("详细平衡检验失败")
    full[~LIVE, :] = 0
    # 10 个暂态的子矩阵保留流向吸收态的损失率，不能再归一化。
    Q = full[np.ix_(LIVE, LIVE)]
    tau = np.linalg.solve(-Q, np.ones(len(Q)))
    if not np.allclose(tau, tau[::-1], rtol=1e-10, atol=1e-11):
        raise ArithmeticError("整体反转不变性检验失败")
    return rates, Q, tau


def first_flip(rates):
    """第一次翻转的等待时间、位置分布、条件恢复概率与单缺陷停留时间。"""
    first = 1 / rates[0].sum()
    positions = rates[0] * first
    waits = 1 / rates[BITS].sum(axis=1)
    returns = rates[BITS, np.arange(4)] * waits
    return first, positions, returns, waits


def survival(energy, temp, Q, mean):
    """计算 S(t)=(exp(Qt) 1)₀。以可逆权重对称化，直接求 10 个本征值。"""
    d = np.exp(-(energy[LIVE] - energy[0]) / (2 * temp))
    H = -Q * d[:, None] / d[None, :]
    np.testing.assert_allclose(H, H.T, rtol=2e-13, atol=1e-14)
    lambdas, vectors = np.linalg.eigh(H)
    weights = vectors[0] * (vectors.T @ d) / d[0]
    if min(lambdas) <= 0:
        raise ArithmeticError("瞬态生成矩阵谱异常")
    np.testing.assert_allclose(weights.sum(), 1, atol=1e-12)
    np.testing.assert_allclose((weights / lambdas).sum(), mean, rtol=1e-6)

    def S(t):
        return np.exp(-np.multiply.outer(t, lambdas)) @ weights

    return S


def time_at(S, p, mean):
    """S(t)=p 的解，p=0.5 时为中位失效时间。"""
    lo, hi = 0.0, mean
    while S(hi) > p:
        hi *= 2
    for _ in range(56):
        mid = (lo + hi) / 2
        if S(mid) > p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def kmc(rates, n, seed):
    """独立的实现。为四个位置分别抽指数等待时间，由最早到期者翻转。"""
    rng = np.random.Generator(np.random.PCG64(seed))
    states = np.zeros(n, dtype=int)
    times = np.zeros(n)
    steps = np.zeros(n, dtype=int)
    active = np.arange(n)
    first = None
    while len(active):
        clocks = rng.exponential(scale=1 / rates[states[active]])
        chosen = clocks.argmin(axis=1)
        times[active] += clocks[np.arange(len(active)), chosen]
        if first is None:
            first = times.copy()
        states[active] ^= BITS[chosen]
        steps[active] += 1
        active = active[LIVE[states[active]]]
    return np.sort(times), first.mean(), np.mean(steps == 2)


def save(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([f"{x:.12g}" if isinstance(x, (float, np.floating)) else x
                             for x in row])


def scan(out):
    """复核整个二维参数网格。"""
    ratios, temps = np.arange(20, 61) / 20, np.arange(8, 81) / 20
    rows = []
    grid = np.empty((len(temps), len(ratios)))
    for j, r in enumerate(ratios):
        energy, _ = geometry(r)
        rotated, _ = geometry(1 / r)
        for i, T in enumerate(temps):
            rates, _, tau = chain(energy, T)
            first, probs, restore, waits = first_flip(rates)
            risk = probs @ (1 - restore)
            grid[i, j] = tau[0]
            # 第一个等式验证旋转不变性，第二个独立验证更新方程。
            rotated_mean = chain(rotated, T)[2][0]
            renewal_mean = (first + probs @ waits) / risk
            if max(abs(rotated_mean / tau[0] - 1), abs(renewal_mean / tau[0] - 1)) > 1e-10:
                raise ArithmeticError(f"旋转或更新方程检验失败，r={r}，T*={T}")
            rows.append([T, r, tau[0], first, probs @ waits, risk, 1 - risk])
    save(out / "全参数扫描.csv", "T星 长宽比 平均首次失效时间 平均首翻时间 "
         "平均单缺陷停留时间 首翻后直接失效概率 首翻后恢复概率", sorted(rows))
    print(f"扫描 {grid.size} 组。正方形最优的温度点占 "
          f"{np.sum(grid.argmax(axis=1) == 0)}/{len(temps)}。")
    print(f"网格内均值随长宽比严格下降：{np.all(np.diff(grid, axis=1) < 0)}，"
          f"随温度严格下降：{np.all(np.diff(grid, axis=0) < 0)}。")


def compare(out, ratio, temp, n, seed):
    pairs, states, flips, summary, curves = [], [], [], [], []
    for i, r in enumerate([1.0, ratio]):
        label = ["正方形", "对照环"][i]
        energy, geometry_rows = geometry(r)
        pairs.extend([[label] + row for row in geometry_rows])
        rates, Q, tau = chain(energy, temp)
        by_state = np.zeros(16)
        by_state[LIVE] = tau
        for k in STATES:
            code = "".join("＋" if s == 1 else "−" for s in SPINS[k])
            display_energy = 0 if abs(energy[k]) < 1e-14 else energy[k]
            states.append([label, r, temp, k, code, M[k], display_energy, by_state[k]])
        mean = tau[0]
        first, probs, restore, waits = first_flip(rates)
        for j, side in enumerate(SIDES):
            flips.append([label, r, temp, side, energy[BITS[j]] - energy[0],
                          rates[0, j], probs[j], waits[j], restore[j], 1 - restore[j]])
        S = survival(energy, temp, Q, mean)
        times, first_mc, risk_mc = kmc(rates, n, seed + i)
        avg = times.mean()
        se = times.std(ddof=1) / np.sqrt(n)
        median = time_at(S, 0.50, mean)
        t90 = time_at(S, 0.90, mean)
        summary.append([label, r, temp, n, seed + i, mean, avg, se, avg - 1.96 * se,
                        avg + 1.96 * se, avg / mean - 1, median, np.median(times),
                        t90, np.quantile(times, .10), first, first_mc, probs @ (1 - restore),
                        risk_mc, probs @ restore, 1 - risk_mc])
        print(f"{label} r={r:g}  T*={temp:g}  解析均值 {mean:.8g}  "
              f"KMC {avg:.8g} ± {1.96*se:.4g}（近似 95% 置信区间半宽）")
        curves.append((mean, S, times))
    ts = np.unique(np.r_[0, 1, 10, 20, 50, 100, 200, 500, 1000,
                         np.linspace(0, 5 * curves[0][0], 251),
                         np.linspace(0, 5 * curves[1][0], 251)])
    columns = [ts]
    for mean, S, times in curves:
        exact = S(ts)
        if np.max(np.diff(exact)) > 1e-11:
            raise ArithmeticError("生存函数单调性检验失败")
        columns.extend([np.clip(exact, 0, 1), 1 - np.searchsorted(times, ts, side="right") / n])

    save(out / "六对几何.csv", "组别 长宽比 i j 距离 距离除以r0 i与连线夹角_度 "
         "j与连线夹角_度 耦合J除以D", pairs)
    save(out / "十六态.csv", "组别 长宽比 T星 编号 自旋_上右下左 m 能量除以D 到首次平票的平均时间", states)
    save(out / "首翻路径.csv", "组别 长宽比 T星 位置 首翻能量代价除以D 速率 首翻位置概率 "
         "翻后平均停留时间 条件恢复概率 条件直接失效概率", flips)
    save(out / "双环核验.csv", "组别 长宽比 T星 轨迹数 PCG64种子 精确均值 模拟均值 均值标准误 "
         "均值区间下限 均值区间上限 相对偏差 精确中位数 模拟中位数 精确九成保持时间 "
         "模拟九成保持时间 精确平均首翻时间 模拟平均首翻时间 精确直接失效概率 "
         "模拟直接失效概率 精确恢复概率 模拟恢复概率", summary)
    save(out / "未失效比例.csv", "时间 正方形精确 正方形模拟 对照环精确 对照环模拟", zip(*columns))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratio", type=float, default=2, help="对照环长宽比，1 至 3")
    parser.add_argument("--temp", type=float, default=1, help="约化温度，0.4 至 4")
    parser.add_argument("--n", type=int, default=100000, help="每组独立轨迹数")
    parser.add_argument("--seed", type=int, default=2026, help="正方形种子，对照环使用该数加一")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "数据",
                        help="输出目录，同名 CSV 将覆盖")
    args = parser.parse_args()
    if not (1 <= args.ratio <= 3 and .4 <= args.temp <= 4):
        parser.error("需要 1 ≤ 长宽比 ≤ 3 且 0.4 ≤ T* ≤ 4")
    if not (2 <= args.n <= 1000000 and args.seed >= 0):
        parser.error("需要 2 至 1000000 条轨迹和非负整数种子")

    levels, counts = np.unique(np.round(geometry(1)[0], 4), return_counts=True)
    np.testing.assert_allclose(levels, [-6.7071, 0, .7071, 5.2929])
    np.testing.assert_array_equal(counts, [2, 8, 4, 2])
    args.out.mkdir(parents=True, exist_ok=True)
    scan(args.out)
    compare(args.out, args.ratio, args.temp, args.n, args.seed)
    print(f"数值自检通过。结果已写入 {args.out.resolve()}")


if __name__ == "__main__":
    main()
