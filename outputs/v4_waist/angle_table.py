from angle_probe import *
p=np.load(D/'pred.npz')
cross=np.loadtxt(D/'cross.csv',delimiter=',',skiprows=1)
lines=['| 层 | 换人体 MAE | 换人体九档命中 | 跨人 5° 排序 | 跨人 10° 排序 | 换人体和伴随动作 MAE | 换人体和节奏 MAE | 换人体和视角 MAE | 三项留出 MAE |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for i in range(1,13):
 def m(k):return metrics(p[f'rms_{i}_{k}'])
 c=cross[i-1]
 rows=[i,round(m('body')['mae'],2),f"{m('body')['exact']:.1%}",f'{c[2]:.1%}',f'{c[3]:.1%}']+[round(m(k)['mae'],2) for k in ['both','tempo','view','strict']]
 lines.append('| '+' | '.join(map(str,rows))+' |')
print(*lines,sep='\n')
(D/'table.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
for key in ['rms','mean','map']:
 print(key,np.round([metrics(p[f'{key}_{i}_both'])['mae'] for i in range(1,13)],2))
for k in ['body','both','strict','tempo','view','interp']:
 ma,n=min((metrics(p[f'rms_{i}_{k}'])['mae'],i)for i in range(1,13))
 a=p[f'rms_{n}_{k}']
 print(k,n,round(ma,2),np.round([np.nanmean(abs(a[V==v]-T[V==v])) for v in range(3)],2),np.round([np.nanmean(abs(a[U==u]-T[U==u])) for u in range(3)],2))
