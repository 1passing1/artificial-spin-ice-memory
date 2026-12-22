"""在同一根磁铁内部比较各个时刻，控制位置、易轴及不随时间变化的制样差异。"""
import zipfile, hashlib
import numpy as np
from scipy.spatial import cKDTree
from apamea import Frame,ARCHIVE,EXPECTED_MD5,write_csv,flip_cost,DATA

def tracks(z,t):
    files=sorted(f for f in z.namelist() if f.startswith(str(t)+'K/'))
    raw=[np.loadtxt(z.open(f)) for f in files]
    skips=[j for j in range(len(raw)-1) if np.array_equal(raw[j],raw[j+1])]
    frames=[Frame.parse(x) for x in raw]
    d=np.median(np.hstack([f.near for f in frames]))
    ok=[f.near>=.55*d for f in frames]
    ids=np.flatnonzero(ok[0])[None,:]
    for j,(f,g) in enumerate(zip(frames,frames[1:])):
        # 同轴、互为最近邻、最大距离门槛，完全不读正负号。
        nxt=np.full(len(f.p),-1)
        for axis in np.unique(f.axis):
            a=np.where(ok[j]&(f.axis==axis))[0]
            b=np.where(ok[j+1]&(g.axis==axis))[0]
            if len(a)==0 or len(b)==0: continue
            dist,forward=cKDTree(g.p[b]).query(f.p[a])
            back=cKDTree(f.p[a]).query(g.p[b])[1]
            valid=(back[forward]==np.arange(len(a)))&(dist<=.25*d)
            nxt[a[valid]]=b[forward[valid]]
        mapped=nxt[ids[-1]]
        ids=np.vstack((ids,mapped))[:,mapped>=0]
    assert all(len(np.unique(ii))==len(ii) for ii in ids)
    p=np.array([f.p[ii]/d for f,ii in zip(frames,ids)])
    u=np.array([f.u[ii] for f,ii in zip(frames,ids)])
    # 要求每帧都在内部。包括边缘磁铁在内的所有几何有效点仍参与计算场。
    inner=np.ones(ids.shape[1],bool)
    for j,(f,k) in enumerate(zip(frames,ok)):
        lo,hi=np.quantile(f.p[k]/d,[.01,.99],axis=0)
        inner &= np.minimum(p[j]-lo,hi-p[j]).min(1)>=2
    change=(u[:-1]*u[1:]).sum(2)<0
    use=np.ones(len(change),bool);use[skips]=False
    # 逐帧测量位置和参与计算的全部磁铁。
    actual=[]
    for j,(f,k) in enumerate(zip(frames[:-1],ok)):
        cost=np.full(len(f.p),np.nan)
        cost[k]=flip_cost(f.p[k]/d,f.u[k])
        actual.append(cost[ids[j]])
    actual=np.array(actual)
    # 第二种做法只使用完整轨迹的中位坐标，计算相同约束下的能量排名。
    geom=np.median(p,axis=0)
    axis=u[0];sgn=np.sign((u*axis).sum(2))
    assert np.allclose(axis*sgn[:,:,None],u)
    delta=geom[:,None]-geom[None,:]
    r=np.linalg.norm(delta,axis=2)
    np.fill_diagonal(r,np.inf)
    direction=delta/r[:,:,None]
    J=(3*(direction*axis[:,None]).sum(2)*(direction*axis[None,:]).sum(2)-axis@axis.T)/r**3
    fixed=(2*sgn*(sgn@J.T))[:-1]
    assert np.allclose(fixed[0],flip_cost(geom,u[0]))
    assert np.isfinite(actual).all()
    return [m[use][:,inner] for m in [actual,fixed,change]],len(skips),ids.shape[1]

def summarize(t,title,c,y,eligible,skips,nfull):
    # 每个位置独立排序。若某站点符合条件的记录少于 20，整条轨迹不参加此对照。
    low=np.zeros_like(y);high=np.zeros_like(y);nsite=0
    for col in range(c.shape[1]):
        ii=np.where(eligible[:,col])[0];q=len(ii)//4
        if len(ii)<20:continue
        order=ii[np.argsort(c[ii,col],kind='stable')]
        if c[order[q-1],col]==c[order[-q],col]:continue
        low[order[:q],col]=True;high[order[-q:],col]=True;nsite+=1
    assert not (low&high).any() and low.sum()==high.sum()>0
    obs=np.stack([low.sum(1),high.sum(1),(low&y).sum(1),(high&y).sum(1)],axis=-1)
    n,m,a,b=obs.sum(0)
    # 条件于已划分好的分组，按整帧连续块重抽，保留空间相关。
    rng=np.random.default_rng(18371+t)
    k=len(y);starts=rng.integers(0,k,(5000,(k+9)//10))
    idx=((starts[:,:,None]+np.arange(10))%k).reshape(5000,-1)[:,:k]
    nl,nh,cl,ch=obs[idx].sum(1).T
    left,right=np.quantile(cl/nl-ch/nh,[.025,.975])
    return [t,title,k,skips,nfull,nsite,n,a,b,a/n,b/m,(a-b)/n,left,right]

def main():
    assert hashlib.md5(ARCHIVE.read_bytes()).hexdigest()==EXPECTED_MD5
    rows=[];keep=[];windows=[]
    with zipfile.ZipFile(ARCHIVE) as z:
        for t in range(250,311,10):
            (actual,fixed,y),skips,nfull=tracks(z,t)
            # 不重叠的十步窗口，每窗按起点而非终点排序，再检查首次可见变向。
            # 帧序号为去重后的索引；先去掉重复过渡，不连接不同温度。
            outcomes=[]
            for start in range(0,len(y)-9,10):
                order=np.argsort(actual[start],kind='stable')
                n=len(order)//4
                assert n>0
                lo,hi=order[:n],order[-n:]
                survived=np.cumsum(y[start:start+10],axis=0)==0
                q=np.stack((survived[:,lo].mean(axis=1),survived[:,hi].mean(axis=1)),axis=1)
                outcomes.append(q)
                windows.append([t,start,start+10,n,q[-1,0],q[-1,1],q[-1,1]-q[-1,0]])
            curves=np.array(outcomes)
            for step in range(10):
                rates=curves[:,step,:]
                assert step==0 or (rates<=curves[:,step-1,:]).all()
                left,right=rates.mean(0)
                keep.append([t,step+1,len(rates),len(rates)*n,left,right,right-left,int(np.sum(rates[:,1]>rates[:,0]))])
            print("10 steps",t,keep[-1],flush=True)
            all_ok=np.ones_like(y)
            stable=all_ok.copy();stable[0]=False;stable[1:]=~y[:-1]
            persistent=stable.copy();persistent[-1]=False;persistent[:-1]&=~y[1:]
            for name,c,eligible in [('逐帧位置',actual,all_ok),('固定位置',fixed,all_ok),('前一过渡未变向',actual,stable),('前后两过渡均未变向',actual,persistent)]:
                row=summarize(t,name,c,y,eligible,skips,nfull);rows.append(row)
                print(t,name,row[5],row[6],*[round(100*v,3) for v in row[-5:]],flush=True)
    write_csv('Apamea同位置时间对照.csv',['温度_K','方案','有效过渡','排除重复','全程可追踪位置数','参与比较的内部位置数','每组次数','低组变向次数','高组变向次数','低组变向率','高组变向率','差值','差下限','差上限'],rows)
    write_csv('Apamea连续保持.csv',['温度_K','有效过渡步数','窗口数','每组起点数','低代价组保持比例','高代价组保持比例','高减低差值','高组占优窗口数'],keep)
    write_csv('Apamea不重叠窗口.csv',['温度_K','去重后起点序号','去重后终点序号','每组起点数','低代价组十步保持比例','高代价组十步保持比例','高减低差值'],windows)
if __name__=='__main__':main()
