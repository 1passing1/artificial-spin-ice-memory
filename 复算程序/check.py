"""只读重建正文关键数字。建议从根目录执行 python reproduce.py。"""
from pathlib import Path
import sys,csv,math,hashlib,zipfile,collections
import numpy as np
R=Path(__file__).resolve().parents[1];D=R/'研究数据';O=R/'原始研究'/'主项目'
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def equal(x,y,tol=1e-10):
    if not math.isclose(float(x),float(y),rel_tol=tol,abs_tol=tol):raise ValueError((x,y))
def manifest():
    file=R/'SHA256SUMS.txt'
    count=0
    for line in file.read_text(encoding='utf-8-sig').splitlines():
        if not line:continue
        h,name=line.split('  ',1)
        f=(R/name).resolve()
        if R not in f.parents or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=h:raise ValueError('校验失败 '+name)
        count+=1
    assert count>100
    print('SHA-256 清单核对通过，文件数',count)
def get(tag,mode=None,gap=None):
    q=read(D/(tag+'.csv'))
    if mode:q=[r for r in q if r['mode']==mode]
    if gap is not None:q=[r for r in q if float(r['gap'])==gap]
    q.sort(key=lambda r:r['word'])
    assert [r['word'] for r in q]==[format(i,'04b') for i in range(16)]
    with np.load(D/(tag+'.npz'),allow_pickle=False) as z:return np.stack([z[r['key']] for r in q])
def core():
    kept=[]
    for tag,m,n,k,weak in [('validation','v4',4000,32659,105),('validation','vb4',4000,33140,124),
                           ('validation','quad',4000,54728,2520),('confirm','quad',10000,157459,9680)]:
        a=get(tag,m)
        assert a.shape==(16,n) and (a>0).all() and (a[np.isfinite(a)]<=20).all()
        h=(a>20).sum(1);assert h.sum()==k and h.min()==weak
        print(tag,m,'连续可读',int(h.sum()),'/',a.size,'最低单字',int(h.min()),'/',n)
        kept.append(h/n)
    equal(np.mean(kept[2]-kept[0]),.344828125)
    equal(np.mean(kept[3]-kept[2]),.12899375)
    equal((8.5**2-64)/64,.12890625)
    assert set(np.flatnonzero(kept[3]==.968))=={6,9}
def batches():
    seen=set();total=0
    for tag in 'pilot main temperature cross validation spacing border size long confirm stress factor hot near'.split():
        with np.load(D/(tag+'.npz'),allow_pickle=False) as z:
            for row in read(D/(tag+'.csv')):
                key=row['key'];tau=z[key];H=float(row['H']);n=int(row['n']);s=int(row['seed'])
                assert s not in seen and tau.shape==(n,) and (tau>0).all() and (tau[np.isfinite(tau)]<=H).all()
                assert int((tau<=H).sum())==int(row['events'])
                equal(np.minimum(tau,H).mean(),row['rmst'])
                if row.get('full')=='1':
                    np.testing.assert_array_equal(tau,z[key+'_hit'].min(axis=1))
                    assert (z[key+'_end'][tau>H]>0).all()
                seen.add(s);total+=n
    assert total==2420384
    print('14 组试验，逐轨迹核对',total,'条，独立种子',len(seen),'个')
def baseline():
    assert len(list((O/'数据').glob('*.csv')))+len(list(O.glob('*.csv')))==24
    for row,ans in zip(read(O/'数据'/'双环核验.csv'),[513.675272271,67.9009989993],strict=True):
        equal(row['精确均值'],ans)
    rows=[r for r in read(O/'数据'/'逐轨迹首达.csv') if float(r['长宽比'])==2]
    assert len(rows)==10000
    times=np.array([float(r['观测时长']) if int(r['首达事件']) else np.inf for r in rows])
    x=np.array([int(r['时刻5累计格数']) for r in rows])
    assert ((times<=5).sum(),(times<=20).sum(),((times>5)&(x>=32)).sum())==(27,7922,9741)
    assert round(x.mean()/64*100,2)==62.52
    history=read(D/'历史分区复核.csv')
    stats=collections.Counter()
    with np.load(D/'历史分区首达.npz') as d:
        for r in history:
            x=d[r['数组键']];earliest=x.min(1)
            n=np.isfinite(earliest).sum()
            assert n==int(r['至少一区中断数']) and int(r['所有区均曾中断数'])==np.isfinite(x).all(1).sum()
            stats[r['条件']]+=n
    assert stats['双位主实验']==7863 and stats['四位主实验']==31999
    print('原项目与历史分区通过，双位中断数',stats['双位主实验'],'四位中断数',stats['四位主实验'])
def stress():
    a=get('hot','quad',.5);b=get('hot','quad',0)
    assert a.shape==b.shape==(16,6000)
    for h,d in [(20,.15716666666667),(100,-.0053125),(140,-.03844791666666667)]:
        equal((a>h).mean()-(b>h).mean(),d)
    equal((b[[0,15]]>100).mean(),.6655)
    equal((a[[0,15]]>100).mean(),.1969166666666667)
    for j,expected in enumerate([1963,7217,7102]):
        with np.load(D/f'mech{j}.npz') as z:
            assert (z['firstK']<=250).sum()==expected
            np.testing.assert_array_equal(z['firstK'][:,None]<=z['ks'],z['K'][:,:,5])
            np.testing.assert_array_equal(z['tau'][:,None]<=z['ts'],z['t'][:,:,5])
    v=np.zeros(73);v[0]=1
    for _ in range(250):
        nxt=np.zeros_like(v);nxt[-1]=v[-1]
        for k in range(72):
            nxt[k+1]+=v[k]*(144-k)/144
            if k:nxt[k-1]+=v[k]*k/144
        v=nxt
    assert round(v[-1]*100,2)==71.76
    with np.load(D/'备选速率.npz') as npz:
        a=npz['tau'];assert a.shape==(64,1500)
        np.testing.assert_array_equal((a>20).sum(1),[int(r['retained']) for r in read(D/'备选速率.csv')])
    print('高温长时、翻转次数、独立递推与备选速率通过')
def gaps():
    # 独立构造 144 个位置，直接套用点偶极表达式并穷举 16 个字。
    xy=[];v=[];zones=[]
    for j in range(9):
        for i in range(9):
            s=(-1)**(i+j)
            if i<8:xy.append((i+.5,j));v.append((s,0))
            if j<8:xy.append((i,j+.5));v.append((0,-s))
    for x,y in xy:zones.append(int(x>4 or (x==4 and y>4))+2*int(y>4 or (y==4 and x<4)))
    z=np.array(zones);v=np.array(v,dtype=float)
    state=np.array([[1-2*int(format(w,'04b')[j]) for j in zones] for w in range(16)])
    def minimum(g):
        pts=np.array(xy)+np.c_[z%2,z//2]*g
        d=pts[:,None,:]-pts[None,:,:]
        r=np.sqrt((d*d).sum(-1));np.fill_diagonal(r,np.inf)
        e=d/r[:,:,None]
        J=((1/math.sqrt(2))/r)**3*(3*(e*v[:,None]).sum(2)*(e*v[None,:]).sum(2)-v@v.T)
        return (2*state*(state@J)).min()
    lo,hi=.4,.5
    for i in range(38):
        m=(lo+hi)/2
        if minimum(m)>0:hi=m
        else:lo=m
    root=min(read(D/'全写入值稳定性.csv'),key=lambda q:abs(float(q['minimum'])))
    equal(hi,root['gap'],1e-9)
    assert round(minimum(.5),3)==.247
    q=read(D/'间距容差逐片.csv')
    for g,h in [(.5,715),(.6,1989)]:
        sub=[r for r in q if r['批次']=='验证' and float(r['间距'])==g]
        assert len(sub)==2000 and sum(float(r['最低代价'])>=0 for r in sub)==h
    with np.load(D/'间距容差首达.npz') as a:
        x=a['tau'];assert x.shape==(160,2,16,32)
        s=(x>20).mean((0,2,3))
        equal(s[0],.98382568359375);equal(s[1],.98543701171875)
    print('独立几何穷举、容差验证通过，理想阵列零点',round(hi,8))
def extended():
    p=read(D/'高温写入频率.csv')[0]
    equal(p['临界权重'],.11496604757836)
    v=read(D/'跨区作用比较.csv')
    for row,ans in zip(v,[.3468,.0653,.2815],strict=True):equal(row['差'],ans)
    x=read(D/'分区连续与终点.csv')
    assert [int(r['中断后恢复到正确的轨迹数']) for r in x[:2]]==[1645,1098]
    print('写入频率、跨区作用和终点统计通过')
def imaging():
    file=O/'apameaData.zip'
    assert hashlib.md5(file.read_bytes()).hexdigest()=='e2bf83356a221c7b5223ab8df614b1a9'
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None and sum(name.endswith('.dat') for name in z.namelist())==685
    f=read(O/'数据'/'Apamea分温度.csv')
    assert sum(int(r['有效过渡']) for r in f)==671
    v=next(r for r in read(O/'数据'/'Apamea同位置时间对照.csv') if r['温度_K']=='290' and r['方案']=='逐帧位置')
    assert [int(v[c]) for c in ['参与比较的内部位置数','每组次数','低组变向次数','高组变向次数']]==[692,15916,2175,501]
    q=read(D/'成像留后检验.csv')
    assert len(q)==7 and all(float(r['基线Brier'])>float(r['加能量Brier']) for r in q)
    for r in q:
        equal(float(r['基线Brier'])-float(r['加能量Brier']),r['改善'])
    print('成像归档、685 帧记录、同位置比较和 7 组留后检验通过')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('请关闭 -O 优化后再运行。')
    if len(sys.argv)==1:manifest()
    core()
    if '--core' not in sys.argv:
        batches();baseline();stress();gaps();imaging();extended()
        from edgeverify import check as verify_edges
        verify_edges()
        assert sorted(int(f.name.split('_')[0]) for f in (R/'研究图表').glob('*.png'))==list(range(1,14))
    print('全部指定核验通过。')

