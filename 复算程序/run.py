"""生成事先约定的比较。每个写入字均独立模拟，汇总时等权。"""
from model import *
import csv, argparse, time
from concurrent.futures import ProcessPoolExecutor, as_completed
def design(tag):
    idx=0
    def group(k,rho,T,mode,num,H=20.,cross=1.,full=False,words=None):
        nonlocal idx
        bits=zones(k,mode).max()+1
        words=words if words is not None else range(2**bits)
        for code in words:
            idx+=1
            seed=base+idx
            yield (f'p{idx:04d}',k,float(rho),float(T),mode,format(code,'0%db'%bits),num,seed,H,cross,full)
    if tag=='main':
        base=31100000
        for rho in (1.,1.4,1.5,2.):
            for mode in ('one','v2','v4','h4','vb4','quad'):
                n={'one':5000,'v2':2500}.get(mode,1250)
                yield from group(8,rho,1.6,mode,n,full=True)
    elif tag=='pilot':
        base=31000000
        for rho in (1.,1.4,1.5,2.):
            for mode in ('v4','quad'):
                yield from group(8,rho,1.6,mode,128,full=True)
    elif tag=='temperature':
        base=31200000
        for rho in (1.,1.4,1.5,2.):
            for T in (1.2,2.0):
                for mode in ('v4','quad'):
                    yield from group(8,rho,T,mode,750)
    elif tag=='cross':
        base=31300000
        for rho in (1.,1.4,1.5,2.):
            for mode in ('v4','quad'):
                yield from group(8,rho,1.6,mode,1250,cross=0.,full=True)
    else:raise ValueError(tag)
def execute(tag,workers):
    start=time.perf_counter()
    tasks=list(design(tag));assert len(set(p[7] for p in tasks))==len(tasks)
    print(tag,len(tasks),'groups',sum(t[6] for t in tasks),'runs',flush=True)
    values={};rows={}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        jobs=[executor.submit(one_job,p) for p in tasks]
        for i,f in enumerate(as_completed(jobs)):
            key,row,tau,first,sums,hits=f.result()
            rows[key]=row;values[key]=tau;values[key+'_which']=first
            if sums is not None:values[key+'_end']=sums;values[key+'_hit']=hits
            if ((i+1)%16==0) or i+1==len(tasks):print(i+1,key,'elapsed',round(time.perf_counter()-start,1),flush=True)
    np.savez_compressed(D/(tag+'.npz'),**{key:values[key] for key in sorted(values)})
    with open(D/(tag+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow('key L rho Tstar mode word n seed H cross full region_size E0 min_dE downhill W0 events rmst mean_sampled_flips'.split())
        for key in sorted(rows):wr.writerow(rows[key])
    print(tag,'done',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('batch',nargs='+')
    parser.add_argument('--workers',type=int,default=6)
    a=parser.parse_args()
    for batch in a.batch:execute(batch,a.workers)

