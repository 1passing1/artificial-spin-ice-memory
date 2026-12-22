"""共享边阵列规模扫描。运行 python -B -X utf8 array_scan.py，仅写入阵列规模扫描.csv。"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from large_verify import geometry, coupling, race, save, T


def run_one(job):
    L, ratio, n, seed = job
    horizon = 5
    xy, axes, cells = geometry("array", L, ratio)
    J = coupling(xy, axes)
    delta = 2 * J.sum(axis=1)
    rng = np.random.Generator(np.random.PCG64(seed))
    groups = [race(J, cells, min(64, n-i), rng, horizon) for i in range(0, n, 64)]
    fr, hits, ties, flips = [np.concatenate(x) for x in list(zip(*groups))[:4]]
    # 以整条独立轨迹为抽样单元，避免将共享边小格视为独立事件。
    hit_count = int(hits.sum())
    p = hit_count / n
    z = 1.96
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    local = fr.mean()
    se = fr.std(ddof=1)/np.sqrt(n)
    print(f"L={L:2d} r={ratio:.1f} seed={seed} n={n} "
          f"global={hit_count}/{n} local={local:.5%} SE={se:.5%}", flush=True)
    return [L, len(J), ratio, T, horizon, n, seed, int((delta < 0).sum()),
            delta.min(), hit_count, p, max(0., center-half) if hit_count else 0.,
            min(1., center+half) if hit_count < n else 1., local, se, ties.mean(),
            flips.mean()]


if __name__ == "__main__":
    assert T == 1.6
    jobs = [(L, r, 500, 199000 + L*100 + round(10*r))
            for L in [4, 8, 12, 16, 24] for r in [1, 1.4, 1.5, 2]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run_one, jobs))
    out = Path(__file__).resolve().parent / "数据"
    out.mkdir(exist_ok=True)
    save(out / "阵列规模扫描.csv", "L 磁体数 长宽比 T星 截止时间 轨迹数 PCG64种子 "
         "初态可降能磁体数 最小翻转代价除以D 全局曾平票轨迹数 全局失效比例 "
         "全局失效比例Wilson95下限 全局失效比例Wilson95上限 曾平票格子平均比例 "
         "曾平票格子比例均值标准误 截止时平票格子平均比例 平均翻转次数", rows)
