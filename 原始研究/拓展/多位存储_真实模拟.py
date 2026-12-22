from pathlib import Path
import csv
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'多位存储_真实模拟结果.csv'
T=1.6; R0=1/np.sqrt(2); N=2000; H=20.; SEED=20261222

def geom(k=8,ratio=2.):
 a,b=np.sqrt(ratio),1/np.sqrt(ratio); e=[]; cells=[]
 for y in range(k+1):
  for x in range(k): e.append(((x+.5)*a,y*b,(-1)**(x+y),0))
 off=len(e)
 for y in range(k):
  for x in range(k+1): e.append((x*a,(y+.5)*b,0,-(-1)**(x+y)))
 for y in range(k):
  for x in range(k):
   top=y*k+x; left=off+y*(k+1)+x; cells.append([top,left+1,top+k,left])
 d=np.asarray(e,float); return d[:,:2],d[:,2:]

def coup(xy,axes):
 n=len(xy);J=np.empty((n,n))
 for st in range(0,n,96):
  ix=slice(st,st+96); d=xy[None,:,:]-xy[ix,None,:]; r=np.linalg.norm(d,axis=-1);r[r==0]=np.inf
  ai=np.einsum('ijk,ik->ij',d,axes[ix])/r; aj=np.einsum('ijk,jk->ij',d,axes)/r
  J[ix]=(R0/r)**3*(3*ai*aj-axes[ix]@axes.T)
 np.testing.assert_allclose(J,J.T,atol=1e-12); return J

def masks(xy):
 a=np.sqrt(2.); x=xy[:,0]; cuts=[-1,2*a,4*a,6*a,999]; ms=[]
 for i in range(4): ms.append((x>=cuts[i])&(x<cuts[i+1]))
 assert [int(m.sum()) for m in ms]==[34,34,34,42], [int(m.sum()) for m in ms]
 return ms

def run(J,ms,init,rng):
 s=np.tile(init,(N,1)).astype(np.int8); f=s@J.T; now=np.zeros(N); alive=np.ones(N,bool); hit=np.full((N,4),np.nan); flips=np.zeros(N,int)
 while alive.any():
  ids=np.flatnonzero(alive); waits=1+np.exp(2*s[ids]*f[ids]/T); dt=rng.standard_exponential(waits.shape)*waits; ch=dt.argmin(1); now[ids]+=dt[np.arange(len(ids)),ch]
  keep=now[ids]<=H; ids2,ch2=ids[keep],ch[keep]
  if len(ids2)==0: alive[ids]=False;continue
  ds=-2*s[ids2,ch2];s[ids2,ch2]*=-1;f[ids2]+=ds[:,None]*J[ch2];flips[ids2]+=1
  for q,m in enumerate(ms):
   z=s[ids2][:,m].sum(1); first=np.isnan(hit[ids2,q])&(z==0); hit[ids2[first],q]=now[ids2[first]]
  alive[ids]=now[ids]<=H
 return hit,flips

def main():
 xy,axes=geom();J=coup(xy,axes);ms=masks(xy); print('磁体分区',[int(m.sum()) for m in ms]); rows=[];rng=np.random.Generator(np.random.PCG64(SEED))
 for word in range(16):
  init=np.ones(len(J),np.int8)
  for q,m in enumerate(ms):
   if (word>>(3-q))&1:init[m]*=-1
  hit,flips=run(J,ms,init,rng); valid=np.isfinite(hit); wordhit=np.any(valid,axis=1)
  row={'写入字':format(word,'04b'),'轨迹数':N,'观察截止':H,'平均翻转次数':float(flips.mean()),'整字失效数':int(wordhit.sum()),'整字失效比例':float(wordhit.mean()),'整字中位首失效时间':float(np.nanmedian(np.where(wordhit,np.nanmin(np.where(valid,hit,np.nan),axis=1),np.nan)))}
  for q in range(4): row[f'位{q+1}失效数']=int(valid[:,q].sum());row[f'位{q+1}失效比例']=float(valid[:,q].mean());row[f'位{q+1}中位首失效时间']=float(np.nanmedian(hit[:,q]))
  rows.append(row);print(row['写入字'],f"整字 {row['整字失效比例']:.3f}")
 with OUT.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()

