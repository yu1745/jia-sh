from follow_eval import *
def matched():
 a=dict(np.load(E/'long_gt.npz'));s=a['starts'];out=[]
 assert len(s)==41 and len(a['gt'])==64
 for n in names:
  sel=a['sel'] if n=='k6_space' else np.arange(len(a['gt']))
  win=np.load(E/f'long_{n}_old.npz')['old']
  for i,w in zip(sel,win):
   for off in [0,30]:
    t=events(a['gt'][i,off:]);hits=[dict(compare(t,events(fuse(w,s,off,k)))) for k in (0,1)]
    for e in t:
     if all(e in h for h in hits):
      out.append(dict(model=n,id=a['ids'][i],offset=off,t=e[1]/30,base=abs(hits[0][e][2]-e[2])*1000/30,alt=abs(hits[1][e][2]-e[2])*1000/30))
  z=[r for r in out if r['model']==n]
  print(n,len(z),[(k,np.mean([r[k] for r in z]),np.median([r[k] for r in z])) for k in ['base','alt']])
 write2('common_delay.csv',out)
def read(file):
 rows=list(csv.DictReader((E/file).open(encoding='utf-8-sig')))
 return [{k:(v if k in ['mode','model'] else float(v)) for k,v in r.items()} for r in rows]
def shared():
 sel=np.load(E/'long_gt.npz');ids=sel['ids'][sel['sel']]
 rows=read('long_details.csv')
 out=[]
 for n in names:
  for mode in ['old','base','depth','turn','both']:
   for alt in (0,1):
    r=[x for x in rows if x['model']==n and x['id'] in ids and x['mode']==mode and x['stride']==alt]
    assert len(r)==16
    out.append(dict(model=n,mode=mode,stride=alt,**aggregate(r)))
    if mode=='old':print(n,alt,[round(out[-1][k],2) for k in ['rot','mm','recall','stability']])
 write2('shared.csv',out)
if __name__=='__main__':matched();shared()
