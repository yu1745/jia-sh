"""Reproduce the motion bridge in a working copy. Keep the sealed v2 archive read-only."""
from pathlib import Path
import sys,subprocess,argparse
H=Path(__file__).resolve().parent
R=H.parents[1]
def run(name,*args):
    print('>',name,*args,flush=True)
    subprocess.run([sys.executable,'-B','-u',str(H/(name+'.py')),*map(str,args)],cwd=R,check=True)
seeds=(125,515,918)
def phase(k):
    if k=='data':
        if not (R/'work/motion_bridge/verified.zip').is_file():run('fetch_emokine')
        for s in ('paired','align','cache_rgb'):run(s)
        run('cache_rgb','real')
        run('pca_rgb')
        run('holdout');run('holdout','pca')
        run('arm_targets')
    if k=='motion':
        for name in ('teacher','clean','robust'):run('train_motion',name)
        run('train_motion','teacher','--mix','--name','teacher_mix')
        run('train_motion','robust','--mix','--name','robust_mix','--teacher','teacher_mix')
    if k=='rgb':
        for seed in seeds:
            for opts in [[],['--suffix','_mix']]:
                run('train_rgb','synth','pseudo','shuffled','sensor','all','--seed',seed,*opts)
            run('train_rgb','synth','--pca','--seed',seed)
            for fold in range(3):
                run('train_rgb','pseudo','sensor','shuffled','relative','all','limited','few','hybrid','--seed',seed,'--fold',fold)
                run('train_rgb','pseudo','sensor','relative','--pca','--seed',seed,'--fold',fold)
    if k=='readout':
        for opts in [[],['--strong']]:run('probe','teacher','h','grid','rgb_synth_125','rgb_pseudo_125','rgb_sensor_125',*opts)
        run('arms','train')
    if k=='evaluate':
        run('verify')
        run('evaluate_motion');run('evaluate_motion','_mix')
        run('evaluate_rgb');run('folds');run('folds','pca');run('sensitivity')
        for name in ('audit','compare','diagnose','retrieval'):run(name)
        run('arms','eval');run('screen_events')
        run('review_media')
        run('review')
if __name__=='__main__':
    phases=['data','motion','rgb','readout','evaluate']
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=phases+['all'])
    a=p.parse_args()
    for name in (phases if a.stage=='all' else [a.stage]):phase(name)
