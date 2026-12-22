"""改变分区或区间距的独立测试。S20 与限制均值验证。间隔以原正方格边长为单位。"""
from model import *
import csv,sys,time
from concurrent.futures import ProcessPoolExecutor, as_completed
def partition(k,kind):
    if not kind.startswith('q_'):return zones(k,kind)
    pattern=kind[2:]
    assert k==8 and len(pattern)==4
    # 以开向上方的半条竖直中线为起点。0 表示该磁体归给左侧，1 表示右侧。
    # 把归属依次转过 90 度得到其余半线。四区大小严格相等。
    x,y=(2*layout(k,1.)[0]).astype(int).T
    z=zones(k,'quad').copy()
    for i,bit in enumerate(pattern):
        u,v=k,2*i+1; row,col=0,int(bit)
        for _ in range(4):
            pick=(x==u)&(y==v)
            assert pick.sum()==1
            z[pick]=2*row+col
            u,v=2*k-v,u
            row,col=col,1-row
    assert np.all(np.bincount(z)==36)
    if pattern=='0000':np.testing.assert_array_equal(z,zones(8,'quad'))
    return z
@lru_cache(maxsize=96)
def matrix(k,rho,mode,gap,fixed):
    z=partition(k,mode)
    xy,axes,cells,J=layout(k,rho)
    xy=xy.copy()
    if gap:
        assert rho==1 and mode=='quad'
        shift=np.c_[z%2,z//2]*gap
        if fixed!=2:xy+=shift
        if fixed:xy*=k/(k+gap)
        J=lv.coupling(xy,axes)
    box=np.prod(np.ptp(xy,axis=0))
    delta=xy[:,None,:]-xy[None,:,:]
    ds=np.linalg.norm(delta,axis=-1);np.fill_diagonal(ds,np.inf)
    assert (not fixed and ds.min()>0.7071067) or fixed or rho!=1
    return z,J,box,ds.min()
def clocks(J,z,initial,T,n,rng,H):
    # 独立实现。为每根磁体直接抽取指数时钟，使用真实参考符号，不改写耦合。
    spins=np.tile(initial,(n,1)).astype(np.int16)
    fields=spins@J.T; time=np.zeros(n);out=np.full(n,np.inf)
    mask=z[:,None]==np.arange(z.max()+1)
    live=np.arange(n);target=np.sign(initial@mask)
    while len(live):
        dt=rng.standard_exponential((len(live),len(J)))*(1+np.exp(2*spins[live]*fields[live]/T))
        q=dt.argmin(1)
        time[live]+=dt[np.arange(len(q)),q]
        keep=time[live]<=H
        live=live[keep];q=q[keep]
        ds=-2*spins[live,q]
        fields[live]+=ds[:,None]*J[q]
        spins[live,q]*=-1
        margin=(spins[live]@mask)*target
        assert np.all(margin>=0)
        flag=(margin==0).any(axis=1)
        out[live[flag]]=time[live[flag]]
        live=live[~flag]
    np.testing.assert_allclose(fields,spins@J.T,atol=1.e-10)
    np.testing.assert_array_equal(np.isfinite(out),((spins@mask)==0).any(axis=1))
    return out
def job(spec):
    key,k,rho,T,mode,gap,fixed,word,n,seed,H,method=spec
    z,J,box,dmin=matrix(k,rho,mode,gap,fixed)
    signs=np.array([1-2*int(x) for x in word],np.int16)[z]
    M=J*signs[:,None]*signs[None,:]
    de=2*M.sum(axis=1)
    rng=np.random.default_rng(seed)
    def simulate(m):
        if method=='clock':return clocks(J,z,signs,T,m,rng,H)
        return race(M,z,T,m,rng,H,False)[0].min(axis=1)
    tau=np.concatenate([simulate(min(320,n-i)) for i in range(0,n,320)])
    diag=[*spec,box,dmin,-M.sum()/2,de.min(),(de<0).sum(),(1/(1+np.exp(de/T))).sum(),
          np.isfinite(tau).sum(),np.minimum(tau,H).mean(),(tau>20).sum(),(tau>5).sum()]
    return key,diag,tau
def plan(tag):
    idx=0
    def group(mode,n,k=8,rho=1.,T=1.6,gap=0.,fixed=0,H=20.,method='gillespie'):
        nonlocal idx
        for w in range(16):
            idx+=1
            yield (f'r{idx:05d}',k,rho,T,mode,gap,fixed,format(w,'04b'),n,base+idx,H,method)
    if tag=='validation':
        base=56000000
        for mode in ('v4','vb4','quad'):
            yield from group(mode,4000,method='clock')
    elif tag=='spacing':
        base=57000000
        for fixed in [0,1]:
            for gap in (0.,.05,.1,.2,.3,.4,.5,.75,1.,1.5,2.):
                if fixed and not gap:continue
                yield from group('quad',750,gap=gap,fixed=fixed)
    elif tag=='border':
        base=58000000
        for i in range(16):
            yield from group('q_'+format(i,'04b'),750)
    elif tag=='size':
        base=59000000
        for k in [4,8,12]:
            for mode in ['vb4','quad']:
                yield from group(mode,625,k=k)
    elif tag=='long':
        base=60000000
        for mode in ['v4','vb4','quad']:
            yield from group(mode,1250,H=100.)
    elif tag=='confirm':
        # 先扫参，再用从未见过的随机种子与逐磁体指数时钟检验 0.5 的间隔。
        base=61000000
        yield from group('quad',10000,gap=.5,method='clock')
    elif tag=='stress':
        base=62000000
        for T in [1.2,1.6,2.]:
            for gap in [0.,.5]:
                yield from group('quad',1500,T=T,gap=gap,H=100.)
    elif tag=='factor':
        # 两因素对照。fixed=0 只平移；1 平移并缩回；2 仅缩小。
        base=63000000
        for gap,fixed in [(0.,0),(.5,0),(.5,1),(.5,2)]:
            yield from group('quad',2500,gap=gap,fixed=fixed)
    elif tag=='hot':
        # 压力测试提示高温下长期效果不确定，独立重复，不与探索批次拼接。
        base=64000000
        for gap in (0.,.5):
            yield from group('quad',6000,T=2.,gap=gap,H=140.)
    elif tag=='near':
        base=65000000
        for gap in [.4,.44,.46,.47,.48,.5,.55,.6,.75,1.]:
            yield from group('quad',1500,gap=gap)
    else:raise ValueError(tag)
def execute(tag,workers):
    tasks=list(plan(tag));print(tag,len(tasks),'groups',sum(t[8] for t in tasks),'runs',flush=True)
    values={};rows={};start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(job,t) for t in tasks]
        for i,f in enumerate(as_completed(jobs)):
            key,row,tau=f.result()
            rows[key]=row;values[key]=tau
            if (i+1)%32==0 or i+1==len(tasks):print(i+1,key,round(time.perf_counter()-start,1),flush=True)
    np.savez_compressed(D/(tag+'.npz'),**{key:values[key] for key in sorted(values)})
    with open(D/(tag+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow('key L rho Tstar mode gap fixed word n seed H method area min_spacing E0 min_dE downhill W0 events rmst S20count S5count'.split())
        for k in sorted(rows):wr.writerow(rows[k])
    print(tag,'done',flush=True)
if __name__=='__main__':
    for t in sys.argv[2:]:execute(t,int(sys.argv[1]))

