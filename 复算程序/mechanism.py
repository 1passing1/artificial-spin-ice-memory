"""单比特机制对照。给定物理时刻及给定事件序号的两套快照，均不在首次平票时停止。"""
from model import *
import csv, sys
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import poisson
from math import comb
TS=np.array([0.,.5,1.,2.,3.,4.,5.,7.,10.,13.,15.,17.,20.])
KS=np.array([0,36,72,100,144,180,200,250,300,360,432,500])
W0=(1/(1+np.exp(2*layout(8,2.)[3].sum(1)/1.6))).sum()
rates=[0.,.5,W0/144]
def batch(args):
    mode,rep,n=args
    seed=41500000+mode*10000+rep
    rng=np.random.default_rng(seed)
    xy,axes,cells,J=layout(8,2.)
    N=len(J);sp=np.ones((n,N),np.int16);fields=np.tile(J.sum(1),(n,1))
    belongs=np.zeros((N,64),np.int16);belongs[cells,np.arange(64)[:,None]]=1
    sums=np.full((n,64),4,np.int16)
    seen=np.zeros((n,64),bool); total=np.full(n,N,np.int16)
    first=np.full(n,np.inf);firstK=np.full(n,np.inf)
    times=np.zeros(n);count=np.zeros(n,np.int32)
    # 列为累计翻转数、时刻、已平格数、当前平格数、总自旋、是否曾全局平票
    snap=np.full((n,len(TS),6),np.nan); sk=np.full((n,len(KS),6),np.nan)
    masks=np.zeros((n,len(TS),18),np.uint8)
    def take(ix,j,target):
        if len(ix)==0:return
        target[ix,j]=np.column_stack([count[ix],times[ix],seen[ix].sum(1),(sums[ix]==0).sum(1),total[ix],first[ix]<np.inf])
        if target is snap:masks[ix,j]=np.packbits(sp[ix]<0,axis=1)
    ix=np.arange(n)
    take(ix,0,snap);take(ix,0,sk)
    due=np.ones(n,dtype=int);idx=1;step=0
    while len(ix):
        if not mode:
            c=(1/(1+np.exp(2*sp[ix]*fields[ix]/1.6))).cumsum(1)
            nt=times[ix]+rng.standard_exponential(len(ix))/c[:,-1]
            pick=(c<rng.random((len(ix),1))*c[:,[-1]]).sum(axis=1)
        else:
            nt=times[ix]+rng.standard_exponential(len(ix))/(N*rates[mode])
            pick=rng.integers(0,N,len(ix))
        # 事件在 t_check 之后才发生时，先用旧状态补齐各观察时刻。
        while True:
            jt=np.flatnonzero(np.r_[TS,np.inf][due[ix]]<nt)
            if not len(jt):break
            jj=ix[jt]
            take(jj,due[jj],snap);due[jj]+=1
        keep=(nt<=TS[-1]) | (step<KS[-1])
        ix=ix[keep]
        if len(ix)==0:break
        pick=pick[keep];times[ix]=nt[keep];count[ix]+=1;step+=1
        ds=-2*sp[ix,pick];sp[ix,pick]*=-1
        if not mode:fields[ix]+=ds[:,None]*J[pick]
        total[ix]+=ds;sums[ix]+=ds[:,None]*belongs[pick]
        seen[ix]|=(sums[ix]==0)
        tie=ix[total[ix]==0]
        first[tie]=np.minimum(first[tie],times[tie])
        firstK[tie]=np.minimum(firstK[tie],step)
        if idx<len(KS) and step==KS[idx]:
            assert len(ix)==n
            take(ix,idx,sk);idx+=1
    np.testing.assert_array_equal(total,sp.sum(1))
    np.testing.assert_array_equal(sums,sp[:,cells].sum(axis=2))
    if not mode:np.testing.assert_allclose(fields,sp@J,atol=5e-11)
    assert np.isfinite(snap).all() and np.isfinite(sk).all()
    assert (snap[:,:,1]<=TS).all() and (sk[:,:,0]==KS).all()
    np.testing.assert_array_equal(first[:,None]<=TS,snap[:,:,5])
    np.testing.assert_array_equal(firstK[:,None]<=KS,sk[:,:,5])
    assert (np.diff(snap[:,:,2],axis=1)>=0).all()
    np.testing.assert_array_equal(144-2*np.unpackbits(masks,axis=2).sum(axis=2).astype(int),snap[:,:,4])
    return snap,sk,masks,np.where(first<=20,first,np.inf),np.where(firstK<=KS[-1],firstK,np.inf)
def exact(N,rate,axis):
    # k 根反向时，以 (N-k)/N 向上、k/N 向下，屏蔽抵达 N/2 后的流量。
    m=N//2;v=np.zeros(m);v[0]=1;weights=[]
    nmax=2600
    for i in range(nmax+1):
        weights.append(v.sum())
        old=v;v=np.zeros(m)
        v[1:]+=old[:-1]*(1-np.arange(m-1)/N)
        v[:-1]+=old[1:]*(np.arange(1,m)/N)
    if axis=='K':return 1-np.array(weights)[KS]
    mix=poisson.pmf(np.arange(nmax+1)[None,:],rate*N*TS[:,None])
    assert np.abs(mix.sum(axis=1)-1).max()<1e-10
    return 1-mix@weights
def summary():
    table=[];ctrl=[]
    for mode,name in enumerate(['偶极耦合','独立半速','独立初速匹配']):
        f=np.load(D/f'mech{mode}.npz')
        for axis,keys in [('t',TS),('K',KS)]:
            arr=f[axis]
            if mode:
                rate=rates[mode];truth=exact(144,rate,axis)
                exactM=np.exp(-2*rate*TS) if axis=='t' else (1-2/144)**KS
                if axis=='t':local=exact(4,rate,axis)
            for j,key in enumerate(keys):
                m=arr[:,j,4]/144;moment=arr[:,j,3]/64;history=arr[:,j,2]/64
                first=arr[:,j,5];tie=(m==0)
                if mode:
                    checks=[(m,exactM[j]),(first,truth[j])]
                    if axis=='t':checks.extend([(history,local[j]),(moment,6*((1-exactM[j]**2)/4)**2)])
                    for tag,(v,ex) in enumerate(checks):
                        err=v.std(ddof=1)/np.sqrt(len(v))
                        ctrl.append([name,axis,key,['m','first','local','instant'][tag],v.mean(),ex,err,(v.mean()-ex)/max(err,1/len(v))])
                ind_p=ind_var=np.nan
                if axis=='t':
                    p=np.unpackbits(f['packed'][:,j,:],axis=1).mean(axis=0)
                    prob=np.array([1.])
                    for x in p:prob=np.convolve(prob,[1-x,x])
                    ind_p=prob[72];ind_var=4*np.sum(p*(1-p))/144**2
                table.append([name,axis,key,len(m),arr[:,j,0].mean(),arr[:,j,1].mean(),moment.mean(),history.mean(),m.mean(),m.var(ddof=1),tie.mean(),int(first.sum()),first.mean(),ind_p,ind_var,*[x.std(ddof=1)/np.sqrt(len(x)) for x in (moment,history,m,first)]])
    for fn,head,rr in [('机制对照','模型 横轴 取值 样本数 平均翻转数 平均最近翻转时刻 瞬时平格 曾平格 平均重叠 重叠方差 瞬时全局平票 全局首次平票数 全局首次平票率 位置独立瞬时平票 位置独立重叠方差 瞬时平格SE 曾平格SE 重叠SE 首次平票SE',table),('独立过程校验','模型 横轴 取值 指标 模拟 精确 标准误 差值除以标准误下限修正',ctrl)]:
        with open(D/(fn+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
            wr=csv.writer(f);wr.writerow(head.split());wr.writerows(rr)
    print('max normalized residual',max(abs(x[-1]) for x in ctrl))
    assert max(abs(x[-1]) for x in ctrl)<5
def main(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for mode in range(3):
            arrays=[np.concatenate(x) for x in zip(*pool.map(batch,[(mode,i,400) for i in range(25)]))]
            np.savez_compressed(D/f'mech{mode}.npz',**dict(zip(['t','K','packed','tau','firstK'],arrays)),ts=TS,ks=KS)
            print(mode,'done',flush=True)
    summary()
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 6)

