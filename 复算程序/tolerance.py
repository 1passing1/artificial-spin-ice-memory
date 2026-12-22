"""先用已算的80片合并扰动阵列选间距，再用新阵列评估初态与连续读出。"""
from design import matrix, zones, layout, D, race, lv
import numpy as np
import sys,csv
from scipy.stats import beta,t
from concurrent.futures import ProcessPoolExecutor
COARSE=(.5,.55,.60,.65,.70,.75,.80)
NTEST=2000
NDYN=160
NWORD=32

def sample(seed):
    rng=np.random.default_rng(seed)
    xy,axes,_,_=layout(8,1.)
    pos=rng.uniform(-.025,.025,xy.shape)
    a=np.deg2rad(rng.uniform(-3,3,len(xy)))
    amp=rng.uniform(.95,1.05,len(xy))
    v=axes*np.cos(a[:,None])+np.column_stack([-axes[:,1],axes[:,0]])*np.sin(a[:,None])
    return xy+pos,v,amp

def coupling(geom,g):
    z=zones(8,'quad')
    xy,v,amp=geom
    M=lv.coupling(xy+g*np.c_[z%2,z//2],v)*amp[:,None]*amp[None,:]
    return M

def static(job):
    seed,gaps=job
    geom=sample(seed);z=zones(8,'quad')
    signs=1-2*((np.arange(16)[:,None]>>(3-z[None,:]))&1)
    rows=[]
    for g in gaps:
        M=coupling(geom,g)
        B=M@(z[:,None]==np.arange(4))
        a=B[np.arange(len(z)),z]
        case=2*(a-np.abs(B).sum(1)+np.abs(a))
        direct=2*(signs@M)*signs
        np.testing.assert_allclose(case,direct.min(0),atol=5e-12)
        rows.append([seed,g,case.min(),int((direct.min(1)<0).sum()),int((direct<0).sum())])
    return rows

def dynamic(job):
    rep,gaps=job
    seed=83000000+rep
    geom=sample(seed);z=zones(8,'quad')
    result=[]
    for j,g in enumerate(gaps):
        M=coupling(geom,g)
        tau=[]
        for w in range(16):
            s=1-2*((w>>(3-z))&1)
            J=M*s[:,None]*s[None,:]
            rng=np.random.default_rng(84000000+rep*1000+j*100+w)
            tau.append(race(J,z,1.6,NWORD,rng,20,False)[0].min(1))
        result.append(np.stack(tau))
    return np.stack(result)

def write(name,head,rows):
    with open(D/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(head.split());w.writerows(rows)

def main(workers):
    with open(D/'扰动逐阵列.csv',encoding='utf-8-sig') as f:
        old={int(r['结构种子']):float(r['全字最小代价']) for r in csv.DictReader(f) if r['扰动']=='三者合并' and float(r['间隔'])==.5}
    assert len(old)==80
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train=[line for r in pool.map(static,[(s,COARSE) for s in old],chunksize=4) for line in r]
        for s,g,m,_,_ in train:
            if g==.5:np.testing.assert_allclose(old[s],m,atol=2e-11)
        def passed(table,g):
            return sum(v[2]>=0 for v in table if v[1]==g)
        # 固定网格，训练批次至少 95% 的阵列通过全字初态检查。
        gstar=next(g for g in COARSE if passed(train,g)>=76)
        print('screen',[(g,passed(train,g)) for g in COARSE],'gstar',gstar,flush=True)
        gaps=(.5,gstar)
        test=[line for r in pool.map(static,[(83000000+i,gaps) for i in range(NTEST)],chunksize=12) for line in r]
        write('间距容差逐片','批次 结构种子 间距 最低代价 降能写入值数 降能字位组合数',
              [[batch,*r] for batch,tab in [('筛选',train),('验证',test)] for r in tab])
        rows=[]
        for batch,tab,span,n in [('筛选',train,COARSE,80),('验证',test,gaps,NTEST)]:
            for g in span:
                h=passed(tab,g)
                lo=beta.ppf(.025,h,n-h+1) if h else 0.
                hi=beta.ppf(.975,h+1,n-h) if h<n else 1.
                rows.append([batch,g,(8+g)**2,n,h,h/n,lo,hi])
        write('间距容差汇总','批次 间距 标称面积 阵列数 通过数 通过比例 下限 上限',rows)
        print('test',rows[-2:],flush=True)
        results=[]
        for n,item in enumerate(pool.map(dynamic,[(i,gaps) for i in range(NDYN)]),1):
            results.append(item)
            if n%40==0:print(n,flush=True)
    a=np.stack(results)
    np.savez_compressed(D/'间距容差首达.npz',tau=a,gaps=gaps,seeds=np.arange(NDYN)+83000000)
    x=(a>20).mean((2,3))
    write('间距容差动态逐片','结构种子 半格保持率 选定间距保持率 差值',
          [[83000000+i,l,r,r-l] for i,(l,r) in enumerate(x)])
    out=[]
    for k,y in zip(('半格','选定间距','配对差'),(x[:,0],x[:,1],x[:,1]-x[:,0])):
        h=t.ppf(.975,NDYN-1)*y.std(ddof=1)/np.sqrt(NDYN)
        out.append([k,NDYN,NWORD,y.mean(),y.mean()-h,y.mean()+h])
    write('间距容差动态汇总','指标 阵列数 每片每字轨迹数 估计 下限 上限',out)
    print(out,flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 4)

