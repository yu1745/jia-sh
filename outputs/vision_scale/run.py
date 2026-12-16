"""Run from the project root using the torch_cuda environment. Resume cached frames."""
import subprocess,sys,os
from pathlib import Path
H=Path(__file__).resolve().parent
def run(script):
    subprocess.run([sys.executable,'-B',str(H/script)],check=True)
if __name__=='__main__':
    run('render.py')
    run('extract.py')
    run('scaling.py')
    run('summary.py')
