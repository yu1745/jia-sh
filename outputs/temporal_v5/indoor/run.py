"""Only frozen, project-tuned ViT-B/16 and the original C40 Pure head."""
from pathlib import Path
import subprocess,sys,time,json
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
RUN='c40_pure_indoor01'
LOG=PROJECT/'cache/runs'/RUN
SAVE=PROJECT/'artifacts/runs'/RUN
sys.path.insert(0,str(HERE.parent))

def main():
    LOG.mkdir(exist_ok=True,parents=True)
    for name in ['encode_indoor','fit_indoor','compare_indoor','playback_indoor']:
        print(time.strftime('%Y-%m-%d %H:%M:%S'),name,flush=True)
        with (LOG/(name+'.log')).open('a',encoding='utf8') as f:
            subprocess.run([sys.executable,'-u','-B',str(HERE/(name+'.py'))],stdout=f,stderr=subprocess.STDOUT,cwd=PROJECT,check=True)
    print(time.strftime('%Y-%m-%d %H:%M:%S'),'complete',flush=True)

if __name__=='__main__':main()
