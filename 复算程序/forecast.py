"""公开成像的按时间留后检验。按同位置选择可追踪点，估计器只从前段学习。"""
from model import *
import csv,zipfile,hashlib
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
from same_site import tracks
from apamea import ARCHIVE,EXPECTED_MD5

def auc(y,p):
    a=y.sum(); b=y.size-a
    return (rankdata(p.ravel())[y.ravel()].sum()-a*(a+1)/2)/(a*b)
def forecast(energy,y,t):
    n,m=energy.shape;k=int(np.floor(.6*n))
    # 保留前一过渡是否变向作为两个模型共有的特征，排除首个无历史过渡。
    train=np.arange(1,k);test=np.arange(k+1,n)
    assert max(train)+1<min(test)
    later=np.vstack([np.zeros_like(y[:1]),y[:-1]]).astype(float)
    E=energy-energy[train].mean(axis=0,keepdims=True)
    E=E/E[train].std()
    def fit(extra):
        X=np.stack([later,E],axis=-1) if extra else later[:,:,None]
        Xtr=X[train];yt=y[train]
        def loss(z):
            pred=z[0]+z[1:m+1]+Xtr@z[m+1:]
            err=expit(pred)-yt
            cost=(np.logaddexp(0,pred)-yt*pred).sum()+.5*(z[1:]@z[1:])
            grad=np.r_[err.sum(),err.sum(0),(Xtr*err[:,:,None]).sum((0,1))];grad[1:]+=z[1:]
            return cost,grad
        result=minimize(loss,np.zeros(1+m+X.shape[-1]),method='L-BFGS-B',jac=True,options={'ftol':1e-12,'maxiter':600})
        if not result.success: raise ValueError(result.message)
        b=result.x
        return expit(b[0]+b[1:m+1]+X[test]@b[m+1:]),b[-1]
    p0,_=fit(False);p1,slope=fit(True);target=y[test]
    b0=((p0-target)**2).mean(1);b1=((p1-target)**2).mean(1)
    # 重抽同一时间块的全部位置。区间不包含拟合重训或样品差异。
    diff=b0-b1; rng=np.random.default_rng(771000+t)
    start=rng.integers(0,len(test),(5000,(len(test)+4)//5))
    ix=((start[:,:,None]+np.arange(5))%len(test)).reshape(5000,-1)[:,:len(test)]
    lo,hi=np.quantile(diff[ix].mean(1),[.025,.975])
    return [t,n,m,len(train),len(test),target.size,int(target.sum()),slope,b0.mean(),b1.mean(),diff.mean(),lo,hi,auc(target,p0),auc(target,p1)]
def run():
    assert hashlib.md5(ARCHIVE.read_bytes()).hexdigest()==EXPECTED_MD5
    rows=[]
    with zipfile.ZipFile(ARCHIVE) as z:
        for t in range(250,311,10):
            (e,fix,y),_,_=tracks(z,t)
            row=forecast(e,y,t);rows.append(row);print(row,flush=True)
    with open(D/'成像留后检验.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('温度 有效过渡 位置数 训练过渡 测试过渡 测试观测 测试变向 能量系数 基线Brier 加能量Brier 改善 改善下限 改善上限 基线AUC 加能量AUC'.split());w.writerows(rows)
if __name__=='__main__':run()

