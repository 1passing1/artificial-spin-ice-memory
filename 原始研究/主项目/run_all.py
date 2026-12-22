"""复算全项目数据。逐项调用，使用相互独立的解释器，防止参数串用。"""
from pathlib import Path
import subprocess,sys
import hashlib
here=Path(__file__).resolve().parent
def catalog():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in list((here/'数据').glob('*.csv'))+list(here.glob('*.csv'))}
before=catalog()
for name in ['verify','large_verify','array_scan','stability','followup','apamea','apamea_geometry','same_site','summary','audit']:
    script=here/(name+'.py')
    if name=='audit' and not script.exists(): continue
    print('运行',script.name,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8',str(script)],cwd=here,check=True)
after=catalog()
print('CSV 文件数量',len(after),'与运行前逐字节不同的文件', [k for k,v in after.items() if before.get(k)!=v])
