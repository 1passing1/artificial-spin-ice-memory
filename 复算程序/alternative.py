"""备选翻转规律。两种速率都在零能差时取 1/2。"""
from design import *
def altcase(args):
    word,mode,gap,seed=args
    z,J,_,_=matrix(8,1.,mode,gap,0)
    sign=(1-2*((word>>(3-z))&1)).astype(np.int16)
    J=J*sign[:,None]*sign[None,:]
    rng=np.random.default_rng(seed)
    def run(n=300):
        s=np.ones((n,len(J)),dtype=np.int16);h=np.tile(J.sum(1),(n,1))
        t=np.zeros(n);g=np.full(n,np.inf)
        reg=(z[:,None]==np.arange(4)).astype(np.int16)
        b=s@reg;ix=np.arange(n)
        while len(ix):
            # 缩放的 Metropolis 单翻速率，详细平衡与 Glauber 相同。
            cw=(.5*np.exp(-np.maximum(0,2*s[ix]*h[ix]/1.6))).cumsum(1)
            t[ix]+=rng.standard_exponential(len(ix))/cw[:,-1]
            ok=t[ix]<=20;ix=ix[ok];cw=cw[ok]
            ch=(cw<rng.random((len(ix),1))*cw[:,[-1]]).sum(1)
            dv=-2*s[ix,ch];s[ix,ch]*=-1
            h[ix]+=dv[:,None]*J[ch];b[ix,z[ch]]+=dv
            tie=(b[ix,z[ch]]==0)
            g[ix[tie]]=t[ix[tie]];ix=ix[~tie]
        np.testing.assert_array_equal(b,s@reg)
        np.testing.assert_allclose(h,s@J,atol=1e-10)
        return g
    tau=np.concatenate([run() for _ in range(5)])
    return [format(word,'04b'),mode,gap,seed,len(tau),int((tau>20).sum()),float((tau>20).mean()),np.minimum(tau,20).mean()],tau
def main(workers):
    v=np.linspace(-30,30,100)
    w=lambda x:.5*np.exp(-np.maximum(0,x))
    np.testing.assert_allclose(np.log(w(v)/w(-v)),-v)
    jobs=[(i,mode,gap,80000900+100*j+i) for j,(mode,gap) in enumerate([('v4',0.),('vb4',0.),('quad',0.),('quad',.5)]) for i in range(16)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rr=list(pool.map(altcase,jobs))
    with open(D/'备选速率.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('word mode gap seed n retained S20 RMST'.split());w.writerows(x[0] for x in rr)
    np.savez_compressed(D/'备选速率.npz',tau=np.stack([x[1] for x in rr]))
    print('S20',np.array([x[0][6] for x in rr]).reshape(-1,16).mean(1))
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 6)

