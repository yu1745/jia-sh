"""Audit only after plan selection. Never pass scorer labels to the miner or student."""
from pose_data import *
from concurrent.futures import ProcessPoolExecutor
def measure(c):
    j,sl,q=poses(c)
    y=labels(j,sl,c['theta'])
    return signals(j[sl],y,c),np.sum(abs(y[:,:32])>=.35,axis=0)

def main():
    rows=json.loads((LOG/'plan.json').read_text())
    summary={}
    with ProcessPoolExecutor(4) as pool:
        for name,group in [('original',old),('new_independent',[c for c in rows if c['variant']<10]),
                           ('new_repeated',[c for c in rows if c['variant']>=10])]:
            counts=Counter()
            active=np.zeros(32,dtype=int)
            for x,a in pool.map(measure,group,chunksize=24):
                counts.update(x);active+=a
            record=dict(windows=len(group),dark_skirt=sum(c['black'] and c['wear'] in ('11','15') for c in group),
                cropped=sum('bottom' in c for c in group),views=Counter(c['wear'] for c in group),
                conditions=counts,frames=dict(zip(map(str,lab['names']),active.tolist())))
            summary[name]=record
            print(name,counts,flush=True)
            dump(LOG/'coverage.json',summary)
if __name__=='__main__':main()
