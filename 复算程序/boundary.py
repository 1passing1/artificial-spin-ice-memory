"""开放边界的单翻能量、首事件和动态对照。始终追踪原 8×8 内的同一组 144 根。"""
from model import D, layout, np
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import csv, sys

T=1.6
H=5.
BLOCK=400
REPS=25
CASES=[(r,p,f) for r in (1.,2.) for p,f in ((0,False),(1,False),(1,True),(2,False))]
BASE=87000000

def save(name,headers,rows):
    with (D/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(headers.split())
        w.writerows(rows)

def key(j):
    r,p,f=CASES[j]
    return f'r{int(r)}_p{p}_'+('fixed' if f else 'free')

def coords(k,r):
    xy,axes,_,J=layout(k,r)
    scale=np.array([np.sqrt(r),1/np.sqrt(r)])
    u=np.rint(2*xy/scale).astype(int)
    np.testing.assert_allclose(u*scale/2,xy,atol=1e-13)
    return u,axes,J

@lru_cache(None)
def setup(j):
    r,p,fixed=CASES[j]
    k=8+2*p
    u,axis,A=coords(8,r)
    v,orient,J=coords(k,r)
    index={tuple(t):i for i,t in enumerate(v)}
    track=np.array([index[tuple(t)] for t in u+2*p])
    assert len(set(track))==144
    np.testing.assert_array_equal(axis,orient[track])
    np.testing.assert_allclose(A,J[np.ix_(track,track)],atol=1e-13)
    active=np.zeros(len(J),bool)
    active[track]=True
    if not fixed: active[:]=True
    edge=((u==0)|(u==16)).any(1)
    horizontal=(u[:,0]%2==1)
    assert edge.sum()==32 and (edge&horizontal).sum()==16
    current_edge=((v==0)|(v==2*k)).any(1)
    assert current_edge.sum()==4*k
    groups={'原外沿':edge,'原内部':~edge,'上下横边':edge&horizontal,'内部横向':~edge&horizontal,
            '左右竖边':edge&~horizontal,'内部竖向':~edge&~horizontal}
    # 两个中心的横纵坐标各差半格。矩形也用这一几何定义，不假定该组距离最近。
    cross=(np.abs(v[track,None,:]-v[None,:,:])==1).all(2)
    delta=2*J.sum(1)
    near=2*(J[track]*cross).sum(1)
    np.testing.assert_array_equal(cross.sum(1),np.where(edge & (p==0),2,4))
    if r==1:np.testing.assert_allclose(near,3*cross.sum(1),atol=1e-12)
    w=active/(1+np.exp(delta/T))
    return u,J,track,active,current_edge,groups,delta,w,near,cross.sum(1)

def simulate(job):
    j,b=job
    rng=np.random.default_rng(BASE+j*10000+b)
    u,J,track,active,_,_,_,_,_,_=setup(j)
    n=BLOCK
    spin=np.ones((n,len(J)),np.int16)
    field=np.tile(J.sum(1),(n,1))
    first=np.full(n,-1,np.int16)
    first_time=np.full(n,np.inf)
    count=np.zeros_like(spin)
    t=np.zeros(n)
    live=np.arange(n)
    step=0
    while len(live):
        cumul=(active/(1+np.exp(2*spin[live]*field[live]/T))).cumsum(1)
        t[live]+=rng.standard_exponential(len(live))/cumul[:,-1]
        ok=t[live]<=H
        ix=live[ok]
        if not len(ix):break
        c=cumul[ok]
        k=(c<=rng.random((len(ix),1))*c[:,[-1]]).sum(axis=1)
        if step==0:
            first[ix]=k
            first_time[ix]=t[ix]
        change=-2*spin[ix,k]
        field[ix]+=change[:,None]*J[k]
        spin[ix,k]*=-1
        count[ix,k]+=1
        step+=1
        live=ix
    np.testing.assert_allclose(field,spin@J,atol=2e-11)
    np.testing.assert_array_equal(spin,1-2*(count%2))
    np.testing.assert_array_equal(count.sum(1)>0,first>=0)
    assert count[:,~active].sum()==0 and count.max()<256
    return first,first_time,count[:,track].astype(np.uint8),count.sum(1).astype(np.int32)

def estimate(x):
    return x.mean(),x.std(ddof=1)/np.sqrt(len(x))

def summary(data):
    sites=[];groups=[];contrast=[];conditions=[]
    for j,(r,p,fixed) in enumerate(CASES):
        label=key(j)
        u,J,track,active,outside,region,de,w,near,num=setup(j)
        first,ft,ct,total=(data[label+'_'+s] for s in ['first','time','count','total'])
        n=len(first)
        assert n==BLOCK*REPS and ct.shape==(n,144)
        z=first>=0
        assert np.all(z==(ft<=H)) and np.all(z==(total>0))
        assert np.all(ct.sum(1)<=total)
        if fixed or not p: np.testing.assert_array_equal(ct.sum(1),total)
        assert np.all(active[first[z]]) and np.all(first[z]<len(J))
        counts=np.bincount(first[z],minlength=len(J))
        rows=np.flatnonzero(z & np.isin(first,track))
        assert np.all(np.diff(track)>0)
        assert (ct[rows,np.searchsorted(track,first[rows])]>0).all()
        anyflip=ct>0
        odd=ct%2
        cond=[label,r,p,int(fixed),T,H,n]
        conditions.append(cond+[BASE+j*10000,BASE+j*10000+REPS-1,len(J),active.sum(),w.sum(),w[outside].sum()/w.sum(),
                                counts[outside].sum(),z.sum(),total.mean(),np.minimum(ft,H).mean(),(1-np.exp(-w.sum()*H))/w.sum()])
        # 只在有首事件的轨迹中对比理论首事件概率。补边时分母包含可翻转的新增磁体。
        for ix,m in enumerate(track):
            sites.append(cond+[ix,m,u[ix,0]/2,u[ix,1]/2,'横' if u[ix,0]%2 else '竖',int(region['原外沿'][ix]),
                               num[ix],near[ix],de[m]-near[ix],de[m],w[m],w[m]/w.sum(),counts[m],
                               anyflip[:,ix].mean(),ct[:,ix].mean(),odd[:,ix].mean()])
        per={}
        for name,mask in region.items():
            idx=track[mask]
            assert len(idx)>0
            prob=w[idx].sum()/w.sum()
            a=anyflip[:,mask].mean(1)
            per[name]=a
            groups.append(cond+[name,len(idx),near[mask].mean(),de[idx].mean()-near[mask].mean(),
                           de[idx].mean(),w[idx].mean(),prob,counts[idx].sum(),z.sum(),
                           *estimate(a),*estimate(ct[:,mask].mean(1)),*estimate(odd[:,mask].mean(1))])
        for a,b in [('原外沿','原内部'),('上下横边','内部横向'),('左右竖边','内部竖向')]:
            i,l=track[region[a]],track[region[b]]
            diff,se=estimate(per[a]-per[b])
            contrast.append(cond+[a,b,(de[l].mean()-de[i].mean()),w[i].mean()/w[l].mean(),
                                  diff,se,diff-1.96*se,diff+1.96*se])
        print(label,'w=',round(w.sum(),5),'P(first on outermost)=',round(w[outside].sum()/w.sum(),6),
              'seen by t=5',np.round([x.mean() for x in per.values()],7),flush=True)
    hdr='条件 长宽比 补圈数 外圈固定 温度 终点 轨迹数 '
    save('边界逐磁体',hdr+'原编号 新编号 横坐标格数 纵坐标格数 方向 原外沿 斜邻数 斜邻贡献 其余贡献 单翻代价 初始速率 首翻概率 首翻次数 曾翻转率 平均次数 终点反向率',sites)
    save('边界分组',hdr+'区域 根数 斜邻贡献 其余贡献 平均单翻代价 单根初始速率 首翻概率 首翻次数 有首翻轨迹数 曾翻转率 曾翻转SE 平均次数 次数SE 终点反向率 终点反向SE',groups)
    save('边界比较',hdr+'组甲 组乙 乙减甲代价 甲乙速率比 曾翻转率甲减乙 差值SE 下限95 上限95',contrast)
    save('边界条件',hdr+'首块种子 末块种子 总根数 可翻根数 初始总速率 当前最外沿首翻概率 当前最外沿首翻次数 有首翻轨迹数 全阵列平均翻转数 首翻限制均时 首翻限制均时理论',conditions)

def main(workers):
    data={}
    D.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j in range(len(CASES)):
            blocks=list(pool.map(simulate,[(j,b) for b in range(REPS)]))
            for name,arr in zip(['first','time','count','total'],zip(*blocks)):
                data[key(j)+'_'+name]=np.concatenate(arr)
            print(key(j),'done',flush=True)
    np.savez_compressed(D/'边界轨迹.npz',**data)
    summary(data)

if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 4)