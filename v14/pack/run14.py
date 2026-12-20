"""This entry point is in pack. Calculations are rerun in a separate sibling tree."""
from pathlib import Path
import shutil,subprocess,sys
if __name__=='__main__':
    root=Path(__file__).resolve().parent.parent
    out=root/'rerun'
    out.mkdir(exist_ok=False)
    for sub in ['pack','extra']:
        dst=out/sub;dst.mkdir()
        for fn in (root/sub).iterdir():
            if fn.suffix in ['.txt','.py']:shutil.copy(fn,dst/fn.name)
    dst=out/'pack'
    (dst/'data').mkdir()
    commands=['inputs14.py','freeze14.py','score14.py','summary14.py','hold14.py','planar14.py','project14.py freeze','project14.py previous','project14.py new','refine14.py','budget14.py','integrated14.py','supplement14.py','finish14.py','confirm14.py prep','confirm14.py score','fit14.py prep','fit14.py test','fit14.py review','cg14.py','control14.py','stats14.py','../extra/reaction14.py','../extra/verify_spatial.py','demo14.py','verify14.py','fig14.py','field14.py']
    for cmd in commands:
        print('Running',cmd,flush=True)
        subprocess.run([sys.executable,*cmd.split()],cwd=dst,check=True)
