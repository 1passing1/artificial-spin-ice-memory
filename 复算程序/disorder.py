"""对同一组扰动前后配对的阵列，等权平均 16 个字。独立统计单位是整片阵列。"""
from design import *
from scipy.stats import t as student
def single(args):
    rep,kind,trials=args
    k=8; seed=71000000+kind*100000+rep*100
    family=['中心位置','磁矩','易轴','三者合并'][kind]
    rng=np.random.default_rng(seed)
    xy,axes,_,_=layout(8,1.)
    pos=rng.uniform(-.025,.025,xy.shape) if kind in (0,3) else 0.
    angle=np.deg2rad(rng.uniform(-3,3,len(xy))) if kind in (2,3) else np.zeros(len(xy))
    amp=rng.uniform(.95,1.05,len(xy)) if kind in (1,3) else np.ones(len(xy))
    vec=axes*np.cos(angle[:,None])+np.column_stack([-axes[:,1],axes[:,0]])*np.sin(angle[:,None])
    z=zones(8,'quad')
    vals=[]
    for j,gap in enumerate([0.,.5]):
        centers=xy+pos+gap*np.c_[z%2,z//2]
        M=lv.coupling(centers,vec)*amp[:,None]*amp[None,:]
        # 将 16 种写入态合并在同一个数组中独立演化。始终保持原投票分区。
        signs=(1-2*((np.arange(16)[:,None]>>(3-z[None,:]))&1)).astype(np.int16)
        init=np.repeat(signs,trials,axis=0)
        cost=2*(signs@M)*signs
        n=len(init); s=init.copy(); fields=s@M
        margin=np.full((n,4),36,np.int16);time=np.zeros(n);first=np.full(n,np.inf)
        ix=np.arange(n)
        simrng=np.random.default_rng(seed+1+j)
        while len(ix):
            c=(1/(1+np.exp(2*s[ix]*fields[ix]/1.6))).cumsum(1)
            time[ix]+=simrng.standard_exponential(len(ix))/c[:,-1]
            keep=time[ix]<=20
            ix=ix[keep];c=c[keep]
            if not len(ix):break
            choice=(c<simrng.random((len(ix),1))*c[:,[-1]]).sum(axis=1)
            v=-2*s[ix,choice]
            fields[ix]+=v[:,None]*M[choice]
            s[ix,choice]*=-1
            margin[ix,z[choice]]+=v*init[ix,choice]
            hit=margin[ix,z[choice]]==0
            first[ix[hit]]=time[ix[hit]]
            ix=ix[~hit]
        np.testing.assert_array_equal(margin,(s*init)@(z[:,None]==np.arange(4)))
        np.testing.assert_allclose(fields,s@M,atol=1e-10)
        assert np.array_equal(first<=20,(margin==0).any(1))
        counts=(first>20).reshape(16,trials).sum(1)
        vals.append([family,rep,seed,seed+1+j,gap,n,cost.min(),(cost<0).sum(),counts.sum(),counts.sum()/n,*counts])
    return vals
def simulate(workers):
    tasks=[(i,kind,32) for kind in range(4) for i in range(80)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[]
        for i,rr in enumerate(pool.map(single,tasks)):
            rows.extend(rr)
            if i%40==39:print(i+1,'/320',flush=True)
    with open(D/'扰动逐阵列.csv','w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow('扰动 阵列号 结构种子 轨迹种子 间隔 轨迹数 全字最小代价 降能字位组合数 保持数 保持率'.split()+[format(i,'04b') for i in range(16)]);wr.writerows(rows)
    with open(D/'扰动汇总.csv','w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow('扰动 阵列数 每阵列每字轨迹数 原四区 保留半格 增益 配对区间下限 配对区间上限 全字无负代价阵列数'.split())
        for j in range(4):
            rr=rows[160*j:160*(j+1)];x=np.array([x[9] for x in rr]).reshape(-1,2)
            delta=x[:,1]-x[:,0];hw=student.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
            wr.writerow([rr[0][0],len(delta),32,*x.mean(axis=0),delta.mean(),delta.mean()-hw,delta.mean()+hw,sum(v[7]==0 for v in rr[1::2])])
if __name__=='__main__':simulate(int(sys.argv[1]) if len(sys.argv)>1 else 6)

