"""Compact, offline 3-D previews of every audited combination. No video cache."""
import base64, json, os, sys, subprocess
if __name__=='__main__':
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
from dance_matrix import OUT, replay_cell, dance, SEED
from pathlib import Path
import numpy as np

NAMES = ('Pelvis','Spine2','Neck','Head','LUpperArm','LForearm','LHand',
         'RUpperArm','RForearm','RHand','LThigh','LCalf','LFoot','RThigh','RCalf','RFoot')
DEST = OUT/'traces'

def pack(cell):
    if cell['attempt'] is None:
        return None
    row = replay_cell(cell)
    cfg = row['appearance']
    if (cfg['body']!=cell['body'] or row['quality'][0]['warnings'] or
        abs(np.max(abs(row['labels'][0]['roll']))-cell['peak_deg'])>.0002):
        raise ValueError(f"Stale cell {cell['index']}. Run dance_matrix first.")
    rig,_ = dance.scale_rig(dance.skeleton(cfg['body']),*cfg['factors'])
    points,_ = dance.gate._points(row['motion'][0,::2],rig)
    xyz = np.stack([points[k] for k in NAMES],axis=1)
    # Independent ranges so even a long traveling phrase preserves lateral details.
    lo, hi = xyz.min((0,1)), xyz.max((0,1))
    stride = np.maximum(hi-lo,.01)/255
    coords = np.rint((xyz-lo)/stride).astype('uint8')
    assert xyz.shape==(60,len(NAMES),3)
    assert np.max(abs(xyz-(lo+coords*stride))) < .01
    return [lo.tolist(),stride.tolist(),base64.b64encode(coords.tobytes()).decode('ascii')]

def run():
    DEST.mkdir(parents=True,exist_ok=True)
    stats=json.loads((OUT/'matrix.json').read_text('utf8'))
    assert stats['seed']==SEED
    v=stats['vocab']
    assert all(list(dance.vocab('fusion',k))==v[k] for k in v)
    width=len(v['torso'])*len(v['arms'])
    if len(sys.argv)==3 and sys.argv[1]=='--part':
        cells=json.loads((OUT/'cells.json').read_text('utf8'))
        for step in range(int(sys.argv[2]),len(v['steps']),3):
            block=cells[step*width:(step+1)*width]
            assert len(block)==width and all(c['ops'][0]==v['steps'][step] for c in block)
            payload=json.dumps([pack(c) for c in block],separators=(',',':'),allow_nan=False)
            path=DEST/f'step{step}.js'
            tmp=path.with_suffix('.tmp')
            tmp.write_text(f'window.loadTraces({step},{payload});','ascii')
            tmp.replace(path)
            print(step,v['steps'][step],len(payload),flush=True)
        return
    jobs=[subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--part',str(i)],
             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) for i in range(3)]
    result=[p.wait() for p in jobs]
    if any(result):raise RuntimeError(result)
    print('Packed',stats['accepted'],'playable phrases')

if __name__=='__main__':run()
