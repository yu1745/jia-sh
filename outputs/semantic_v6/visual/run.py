"""Resume the controlled B/L run, one GPU job at a time."""
from fetch import HERE,ROOT,FILE,digest,SHA
import sys,subprocess
def main():
    if not FILE.exists() or digest(FILE)!=SHA:
        subprocess.run([sys.executable,'-u','-B',str(HERE/'fetch.py')],check=True)
    for name in ['encode','fit_visual','evaluate']:
        with (ROOT/f'{name}.log').open('a',encoding='utf8') as log:
            print('Starting',name,flush=True)
            subprocess.run([sys.executable,'-u','-B',str(HERE/(name+'.py'))],stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Complete',flush=True)
if __name__=='__main__':main()
