"""8×8 有限阵列。逐事件检查各区首次平票，未出现为 +inf，早停仅用于首达分析。"""
from pathlib import Path
import os,sys
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import numpy as np
from functools import lru_cache
R=Path(__file__).resolve().parents[1]
D=R/'研究数据'
sys.path.insert(0,str(R/'原始研究'/'主项目'))
import large_verify as lv

@lru_cache(maxsize=128)
def layout(k,rho):
    xy,axes,cells=lv.geometry('array',k,rho)
    J=lv.coupling(xy,axes)
    return xy,axes,cells,J

def zones(k,mode):
    # 在半格坐标中精确处理边界，消除浮点误差。顺序为先行后列。
    xy=layout(k,1.)[0]
    x,y=np.rint(xy*2).astype(int).T
    if mode=='one': return np.zeros(len(x),int)
    if mode=='quad':
        # 中线上的磁体按旋转对称的方式各归一区。左上含上半条竖中线，
        # 右上含右半条横中线，右下含下半条竖中线，左下含左半条横中线。
        col=(x>k)|((x==k)&(y>k))
        row=(y>k)|((y==k)&(x<k))
        z=col.astype(int)+2*row
    elif mode in ('v2','h2','v4','h4','vb4','hb4','vb2','hb2'):
        m=int(mode[-1])
        u,v=(x,y) if mode[0]=='v' else (y,x)
        assert k%m==0
        z=np.minimum((u*m)//(2*k),m-1)
        if 'b' in mode:
            for j in range(1,m):
                ids=np.where(u==2*k*j//m)[0]
                # 每条切线取一段连续磁体归入左区/上区
                left_n=k*j//m
                selected=ids[np.argsort(v[ids])[:left_n]]
                z[selected]=j-1
    else: raise ValueError(mode)
    count=np.bincount(z)
    assert count.sum()==2*k*(k+1) and (count%2==0).all() and (count>0).all()
    if mode=='quad' or 'b' in mode:assert np.ptp(count)==0
    return z

def make(k,rho,mode,word,cross=1.):
    z=zones(k,mode); nb=z.max()+1
    assert len(word)==nb
    sign=np.array([1-2*int(i) for i in word],dtype=np.int16)
    init=sign[z]
    J=layout(k,rho)[3]
    # 将自旋改写为与各自目标方向的重叠。把目标符号并入耦合矩阵。
    JJ=(J*init[:,None])*init[None,:]
    if cross!=1.:JJ[z[:,None]!=z[None,:]]*=cross
    return JJ,z,init

def race(J,z,T,n,rng,H,full=False):
    # 每步先抽取总速率指数等待时间，再按速率选磁体，只有未超时的翻转才生效。
    N=len(J); size=np.bincount(z)
    cur=np.ones((n,N),dtype=np.int16)
    field=np.tile(J.sum(axis=1),(n,1))
    sums=np.tile(size,(n,1)).astype(np.int16)
    time=np.zeros(n); hits=np.full((n,len(size)),np.inf)
    live=np.arange(n); flips=np.zeros(n,np.int32)
    while len(live):
        rates=1/(1+np.exp(2*cur[live]*field[live]/T))
        c=rates.cumsum(axis=1)
        time[live]+=rng.standard_exponential(len(live))/c[:,-1]
        ok=time[live]<=H
        ix=live[ok]
        if len(ix)==0:break
        c=c[ok]
        choice=(c<rng.random((len(ix),1))*c[:,[-1]]).sum(axis=1)
        val=-2*cur[ix,choice]
        field[ix]+=val[:,None]*J[choice]
        cur[ix,choice]*=-1
        sums[ix,z[choice]]+=val
        flips[ix]+=1
        tie=sums[ix,z[choice]]==0
        i,j=ix[tie],z[choice[tie]]
        hits[i,j]=np.minimum(hits[i,j],time[i])
        live=ix if full else ix[~tie]
    np.testing.assert_allclose(field[:6],cur[:6]@J,atol=5e-11)
    np.testing.assert_array_equal(sums,cur@(z[:,None]==np.arange(len(size))))
    if not full:
        assert np.all((sums==0).any(axis=1)==np.isfinite(hits).any(axis=1)) and (sums>=0).all()
    return hits,sums,flips

def one_job(spec):
    key,k,rho,T,mode,word,n,seed,H,cross,full=spec
    J,z,init=make(k,rho,mode,word,cross)
    rng=np.random.default_rng(seed)
    chunks=[race(J,z,T,min(384,n-i),rng,H,full) for i in range(0,n,384)]
    hits,sums,flips=(np.concatenate(a) for a in zip(*chunks))
    tau=hits.min(axis=1)
    winner=np.where(np.isfinite(tau),hits.argmin(axis=1),-1).astype(np.int8)
    de=2*J.sum(axis=1); W=(1/(1+np.exp(de/T))).sum()
    diag=[key,k,rho,T,mode,word,n,seed,H,cross,int(full),'/'.join(map(str,np.bincount(z))),
          -J.sum()/2,de.min(),(de<0).sum(),W,int(np.isfinite(tau).sum()),np.minimum(tau,H).mean(),flips.mean()]
    return key,diag,tau,winner,(sums if full else None),(hits if full else None)

