"""离线复算入口。默认只读核查。其他模式在新目录内运行，不触及随包数据。"""
from pathlib import Path
import sys,os,argparse,subprocess,shutil,datetime
R=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='check',choices=['check','figures','core','boundary','all'])
    p.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1))
    p.add_argument('--out',type=Path,help='尚不存在的输出文件夹')
    a=p.parse_args()
    if not 1<=a.workers<=60:p.error('workers 请在 1 至 60 之间选择。')
    if not __debug__:p.error('请关闭 -O 优化，以便运行数值断言。')
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',PYTHONUNBUFFERED='1',PYTHONOPTIMIZE='0')
    def call(path,*args):
        print('运行',path.name,*args,flush=True)
        subprocess.run([sys.executable,'-B','-X','utf8',str(path),*map(str,args)],env=env,cwd=path.parent,check=True)
    if a.action=='check':
        call(R/'复算程序'/'check.py')
        return
    dst=(a.out or R.parent/('独立复算_'+a.action+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if dst.exists() or dst==R or any(y in dst.parents for y in (R/'复算程序',R/'原始研究',R/'研究数据',R/'研究图表')):
        p.error('请选择一个尚不存在、位于程序和数据目录外的新文件夹。')
    dst.mkdir(parents=True,exist_ok=False)
    print('输出至',dst,flush=True)
    C=dst/'复算程序'; O=dst/'原始研究'; D=dst/'研究数据'
    shutil.copytree(R/'复算程序',C,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(R/'原始研究'/'主项目',O/'主项目',ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.csv','*.md') if a.action!='figures' else shutil.ignore_patterns('__pycache__','*.pyc'))
    if a.action=='figures':
        shutil.copytree(R/'研究数据',D)
        call(C/'interpret.py')
        call(C/'analyse.py')
        call(C/'plots.py')
    else:
        D.mkdir()
        if a.action=='boundary':
            call(C/'boundary.py',a.workers)
            call(C/'edgeverify.py')
            call(C/'edgeplot.py')
        elif a.action=='all':
            shutil.copytree(R/'原始研究'/'拓展',O/'拓展',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
            (O/'主项目'/'数据').mkdir(exist_ok=True)
            call(O/'主项目'/'run_all.py')
            call(C/'recheck.py')
            call(C/'mechanism.py',a.workers)
            call(C/'boundary.py',a.workers)
            call(C/'run.py','pilot','main','temperature','cross','--workers',a.workers)
            call(C/'design.py',a.workers,'validation','spacing','border','size','long','confirm','stress','factor','hot','near')
            call(C/'disorder.py',a.workers)
            call(C/'tolerance.py',a.workers)
            call(C/'alternative.py',a.workers)
            call(C/'forecast.py')
            call(C/'interpret.py')
            call(C/'analyse.py')
            call(C/'plots.py')
            call(C/'check.py','--data')
        else:
            call(C/'design.py',a.workers,'validation','confirm')
            call(C/'check.py','--core')
    print('完成。新结果位于',dst,flush=True)
if __name__=='__main__':main()
