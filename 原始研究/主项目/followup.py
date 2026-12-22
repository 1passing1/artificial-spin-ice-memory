"""用总速率和加权抽样跟踪同一批轨迹。检验观察期限和首达分布。"""
import numpy as np
import large_verify as sim
from pathlib import Path
out=Path(__file__).resolve().parent/'数据'
def path(J, cells, N, rng, H=20.0):
    n = len(J)
    s = np.ones((N,n), dtype=np.int16)
    field = np.tile(J.sum(axis=1), (N,1))
    t = np.zeros(N)
    first_global = np.full(N, np.inf)
    first_local = np.full((N,len(cells)), np.inf)
    hits = np.zeros((n,len(cells)), dtype=np.int16)
    hits[cells, np.arange(len(cells))[:,None]] = 1
    sums = np.full_like(first_local,4,dtype=np.int16)
    total = np.full(N,n,dtype=np.int16)
    ix = np.arange(N)
    while len(ix):
        w = 1/(1+np.exp(2*s[ix]*field[ix]/1.6))
        c = w.cumsum(axis=1)
        t[ix] += rng.exponential(1/c[:,-1])
        keep = t[ix] <= H
        ix,c = ix[keep],c[keep]
        event = (c < rng.random((len(ix),1))*c[:,[-1]]).sum(axis=1)
        ds = -2*s[ix,event]
        field[ix] += ds[:,None]*J[event]
        s[ix,event] *= -1
        sums[ix] += ds[:,None]*hits[event]
        total[ix] += ds
        rows,cols = np.where(sums[ix]==0)
        rows=ix[rows]
        first_local[rows,cols] = np.minimum(first_local[rows,cols],t[rows])
        anyties=ix[total[ix]==0]
        first_global[anyties] = np.minimum(first_global[anyties],t[anyties])
    np.testing.assert_allclose(field,s@J,atol=1e-10)
    np.testing.assert_array_equal(sums,s[:,cells].sum(axis=-1))
    np.testing.assert_array_equal(total,s.sum(axis=1))
    return first_global,first_local

def main():
    out.mkdir(exist_ok=True)
    rows, summary, traj = [],[],[]
    N=10000
    for k,r in enumerate([1,1.4,1.5,2]):
        xy,axis,cells=sim.geometry('array',8,r)
        J=sim.coupling(xy,axis)
        seed=66001+k
        rng=np.random.Generator(np.random.PCG64(seed))
        g,f=map(np.concatenate,zip(*(path(J,cells,400,rng) for _ in range(N//400))))
        for i,x in enumerate(g):
            traj.append([r,i+1,int(np.isfinite(x)),min(x,20),*[int((f[i]<=t).sum()) for t in [1,5,10,15,20]]])
        for t in np.linspace(0,20,81):
            q=(f<=t).mean(axis=1)
            count=int((g<=t).sum())
            p=count/N
            z=1.96
            ctr=(p+z*z/(2*N))/(1+z*z/N)
            hw=z*np.sqrt(p*(1-p)/N+z*z/(4*N*N))/(1+z*z/N)
            rows.append([r,seed,N,t,q.mean(),q.std(ddof=1)/np.sqrt(N),count,p,max(0,ctr-hw),min(1,ctr+hw)])
        clipped=np.minimum(g,20)
        summary.append([r,seed,N,clipped.mean(),clipped.std(ddof=1)/np.sqrt(N),
            *[val if np.isfinite(val) else '>20' for val in np.sort(g)[[999,4999]]]])
        print(summary[-1],rows[-1],flush=True)
    sim.save(out/'等时追踪.csv','长宽比 种子 轨迹数 时间 局部累计比例 局部标准误 全局失效次数 全局失效概率 下限 上限',rows)
    sim.save(out/'限制平均时间.csv','长宽比 种子 轨迹数 限制均值 标准误 九成保持时间 中位失效时间',summary)
    sim.save(out/'逐轨迹首达.csv','长宽比 轨迹编号 首达事件 观测时长 时刻1累计格数 时刻5累计格数 时刻10累计格数 时刻15累计格数 时刻20累计格数',traj)
if __name__=='__main__':
    main()
