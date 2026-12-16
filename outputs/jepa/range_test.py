from pathlib import Path
import numpy as np,csv,json
D=Path(__file__).resolve().parent/'hi'
q=np.load(D.parents[2]/'work/axes32/rgb.npz')
z=q['test'][:,:,2];z=z-z[:,:1]
ids=q['test_ids'];rows=list(csv.DictReader((D/'details.csv').open()))
table=['','## 按真实前后移动范围分组','','按每段 8 秒的前后位置最大值减最小值事后划分，阈值只用于诊断。零位移表示始终预测与首帧深度相同。数值为毫米 MAE。','','|范围|动作数|零位移|原 ResNet|重渲染 ResNet|原 V-JEPA|四层微调|','|---|---:|---:|---:|---:|---:|---:|']
for label,sel in [('小于 0.30 m',np.ptp(z,axis=1)<.3),('至少 0.30 m',np.ptp(z,axis=1)>=.3)]:
 vals=[abs(z[sel]).mean()*1000]
 for name in ['resnet','resized','low','high']:
  a=[r for r in rows if r['domain']=='video' and r['model']==name]
  assert np.array_equal([int(r['id']) for r in a],ids)
  vals.append(np.array([float(r['depth_mm']) for r in a])[sel].mean())
 table.append('|'+label+'|'+str(sel.sum())+'|'+'|'.join(f'{v:.1f}' for v in vals)+'|')
print(*table[-2:],sep='\n')
p=D/'README.md'
p.write_text(p.read_text(encoding='utf8').split('## 按真实前后')[0].rstrip()+'\n'+'\n'.join(table)+'\n',encoding='utf8')
