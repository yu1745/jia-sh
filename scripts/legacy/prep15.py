from pathlib import Path
src=Path('prep.py').read_text()
exec((src[:src.index("b=Path('Xbot")]+src[src.index('side='):]).replace('[1,3,12]','[1,15]').replace("Path('clips.txt')","Path('test15.txt')"))
z=a['position']
print(z.min(0),z.max(0))
for i in range(0,len(z)-180,300):print(i,np.ptp(z[i:i+180],0).round(1))
