"""Production smoke tests: replay, shard indexing, mixed clocks and custom gestures."""
from primitive_bank import replay,spec,dest,generate,stream,json,np,score,inspect,compile_score,skeleton
from primitive_stream import event,validate
import itertools

def run():
 sample=generate(961,0,frames=397,paired=True)
 again=replay(json.loads(json.dumps(spec(sample),allow_nan=False)))
 np.testing.assert_array_equal(sample['motion'],again['motion'])
 assert sample['motion'].shape==(2,397,87)
 np.testing.assert_allclose(sample['labels'][0]['roll'],-sample['labels'][1]['roll'],atol=.01)
 single=list(itertools.islice(stream(332,start=91),9))
 for worker in range(3):
  items=itertools.islice(stream(332,start=91,rank=worker,workers=3),3)
  for a,b in zip(items,single[worker::3]):
   assert a['plan']==b['plan']
   np.testing.assert_array_equal(a['motion'],b['motion'])
 p=score(362,3,frames=720,forces=dict(
  steps=[event('walk',0,150,cycles=2),event('turn',150,312,cycles=2),
         event('stand',312,510),event('arc',510,720,cycles=2)],
  roll=[event('curve',0,720,points=[0,1,-1,.3,0,.8,-.4,.2,.9,0,-1,.5,0])],
  L='wave',R='rest'))
 p['layers']=[dict(joint='head',keys=[[168,0,0,0],[208,0,18,0],[257,0,0,0]])]
 valid=compile_score(p,skeleton('01'))[0]
 assert valid.shape==(720,87) and np.isfinite(valid).all()
 p['tracks']['steps'][1]['start']+=1
 try:validate(p)
 except ValueError:pass
 else:raise AssertionError('gap accepted')
 d=dest/'examples'
 for f in d.glob('*.json'):
  r=replay(json.loads(f.read_text()))
  np.testing.assert_array_equal(r['motion'],np.load(f.with_suffix('.npz'))['motion'])
 print('replay, 3 shards, controls, invalid score, saved clips OK')
if __name__=='__main__':run()
