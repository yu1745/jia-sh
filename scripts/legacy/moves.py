import json,base64,numpy as np
from pathlib import Path
moves={}
for i in [1,3,12]:
 path=Path('../outputs/labels')/str(i)
 info=json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
 with np.load(path.with_suffix('.npz')) as a:
    moves[i]=dict(seconds=info['return_seconds'],fade=info['fade_seconds'])
    for k in ('norm','return'):
        x=a['position_'+k]
        assert abs(x).max()<=1 and not x[0].any()
        if k=='return': assert not x[-1].any()
        moves[i][k]=base64.b64encode(x.astype('<f4').tobytes()).decode()
Path('moves.txt').write_text(json.dumps(moves))
