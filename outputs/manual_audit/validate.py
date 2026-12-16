"""Validate the sparse manual review table without opening videos or predictions."""
from pathlib import Path
import csv
from collections import Counter

def check():
    with Path(__file__).with_name('annotations.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    axis={'arm_up':{'up','down'},'arm_side':{'screen_left','screen_right'},
          'hip_side':{'screen_left','screen_right'},'turn':{'screen_left','screen_right'},
          'squat':{'down'},'bend':{'forward'}}
    seen=set()
    windows=set()
    last={}
    for row in sorted(rows,key=lambda x:int(x['start_f'])):
        uid=row['id']
        assert uid not in seen and row['note'] and None not in row,uid
        seen.add(uid)
        source=row['source']
        w=int(row['window_s'])
        windows.add((source,w))
        assert row['subset']==('extra' if w==44 else 'main'),uid
        a,b=[int(row[x+'_f']) for x in ('start','end')]
        assert w*30<=a<b<=(w+8)*30,uid
        action,status=row['action'],row['status']
        assert action in axis and status in {'present','absent','unknown'},uid
        assert row['trunk'] in {'stable','moving','unknown'},uid
        assert row['confidence'] in {'high','medium'} and row['review_fps'] in {'6','30'},uid
        assert a>=last.get((source,action),-1),uid
        last[source,action]=b
        if status=='present':
            assert a<=int(row['peak_f'])<b and row['direction'] in axis[action],uid
        else:
            assert not row['peak_f'] and not row['peak_s'],uid
            assert row['direction']=='none' or (status=='unknown' and row['direction']=='opposing'),uid
        if status=='present' and action=='turn':
            assert row['turn_type'] in {'via_back','to_front','to_back'},uid
        else:
            assert row['turn_type']=='',uid
        for k in ('start','end','peak'):
            if row[k+'_f']:
                assert abs(float(row[k+'_s']) - int(row[k+'_f'])/30) <= .00005,uid
    assert windows=={(s,w) for s in ('first','second','occlusion','wide') for w in (8,24,44,68)}
    for key in ['source','subset','action']:
        print('counts by',key,'(present, absent, unknown)')
        for k in sorted({r[key] for r in rows}):
            sub=[r for r in rows if r[key]==k]
            print(k,*(sum(r['status']==s for r in sub) for s in ('present','absent','unknown')))
    print('stable torso high-confidence arm positives', Counter(
        r['direction'] for r in rows if r['status']=='present' and r['trunk']=='stable'
        and r['confidence']=='high' and r['action'].startswith('arm_')))
    print('passed',len(rows),'rows in',len(windows),'windows')
if __name__=='__main__':
    check()
