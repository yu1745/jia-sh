from render import *
import packed
from concurrent.futures import ThreadPoolExecutor
def main(part='extra',count=120):
 dest=P/part;jobs=json.loads((dest/'plan.json').read_text())
 index=0
 while (dest/f's{index:03}.json').exists():index+=1
 if index:packed.build(part,index)
 cursor=json.loads((dest/f's{index-1:03}.json').read_text())['cursor'] if index else 0
 with ThreadPoolExecutor(4) as pool:
  while index<count:
   start=cursor;pending={};group=[];blocks=[]
   def store(i,frame):
    nonlocal index,cursor,group,blocks
    if index>=count:return
    pending[start+i]=frame
    assert len(pending)<48
    while cursor in pending and index<count:
     a=pending.pop(cursor);c=jobs[cursor];cursor+=1
     if a is None:continue
     blocks.append(pool.submit(packed.pack,a))
     group.append(c)
     if len(group)==100:
      dst=packed.C/f'{part}{index:03}.lz4'
      data=[f.result() for f in blocks]
      with dst.with_suffix('.direct').open('wb') as f:
       np.cumsum([808]+list(map(len,data)),dtype='<i8').tofile(f);f.writelines(data)
      dst.with_suffix('.direct').replace(dst)
      meta=dest/f's{index:03}.json'
      meta.with_suffix('.tmp').write_text(json.dumps(dict(cursor=cursor,jobs=group)))
      meta.with_suffix('.tmp').replace(meta)
      index+=1;blocks=[];group=[]
      print(time.strftime('%H:%M:%S'),part,index*100,cursor,flush=True)
   end=min(len(jobs),start+min(2100,(count-index)*100+50))
   assert end>start
   stream.render(jobs[start:end],store,1)
   if index<count:cursor=json.loads((dest/f's{index-1:03}.json').read_text())['cursor']
if __name__=='__main__':main()


