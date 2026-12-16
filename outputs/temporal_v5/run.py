"""Idempotent local pipeline with separate GPU processes and per-stage logs."""
import argparse, sys, subprocess, time, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
CACHE=PROJECT/'cache/runs/temporal_v5'

def stage(log,script,*args):
    print(time.strftime('%H:%M:%S'),log,flush=True)
    file=CACHE/(log+'.log')
    with file.open('a',encoding='utf8') as stream:
        result=subprocess.run([sys.executable,'-u','-B',str(HERE/script),*args],cwd=PROJECT,
                              stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        print(file.read_text(encoding='utf8',errors='replace')[-1500:],flush=True)
        raise RuntimeError(f'{log} failed with status {result.returncode}')
def ready():
    return all((CACHE/k/f'{i}.npy').is_file() for k in 'ABCD'
               for i in [*range(1964),*(f'real{j}' for j in range(63))])
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait-for-encoder',action='store_true')
    args=parser.parse_args()
    CACHE.mkdir(exist_ok=True,parents=True)
    if args.wait_for_encoder:
        while not ready():
            f=CACHE/'encode.log'
            if f.exists() and ('Traceback' in f.read_text(errors='replace')[-1600:] or time.time()-f.stat().st_mtime>360):
                raise RuntimeError('External cache job stalled, rerun without --wait-for-encoder')
            time.sleep(20)
    else:stage('encode_run','cache_features.py')
    assert ready()
    stage('diagnostic','experiment.py','diagnostic')
    for k in 'ABCD':
        stage('train_'+k,'experiment.py','run',k)
    stage('paired_effects','effects.py')
    stage('hip','hip.py')
    print(time.strftime('%H:%M:%S'),'complete',flush=True)
if __name__=='__main__':main()
