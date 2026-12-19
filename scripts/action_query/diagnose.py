from expand import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
names=['扭胯','下蹲','摆臂','弯腰','胸椎后伸']
def run():
 jobs=plan()[dev_end+half:]
 t=np.array([j['y'] for j in jobs])
 axis=np.array([j['axis'] for j in jobs[::2]])
 data={}
 for k in ['A1','D1','A','B','C','D','AL','DL']:
  folder=out/('long' if k.endswith('L') else 'small' if k.endswith('1') else '.')
  if not (folder/'history37.json').exists():continue
  p=np.mean([np.load(folder/f'pred{i}.npz')[k[0]][half:] for i in [11,23,37]],axis=0)
  dp=p[1::2]-p[::2];dt=t[1::2]-t[::2]
  mat=np.array([np.abs(dp[axis==j]).mean(0) for j in range(5)])
  target=np.array([dt[axis==j,j].mean() for j in range(5)])
  signed=np.array([dp[axis==j,j].mean() for j in range(5)])
  data[k]=dict(abs_change=mat.tolist(),target=target.tolist(),response=signed.tolist(),gain=(signed/target).tolist())
  print(k,(signed/target).round(3))
 (out/'effects.json').write_text(json.dumps(data,indent=2))
 if 'DL' not in data:return
 fig,axs=plt.subplots(1,3,figsize=(13,4.2),layout='constrained')
 for ax,k,title in zip(axs,['A','D','DL'],['共享特征 A · 400 步','独立 Query + 反事实 D · 400 步','独立 Query + 反事实 D · 1200 步']):
  mat=np.array(data[k]['abs_change'])
  ax.imshow(mat,vmin=0,vmax=.7,cmap='GnBu')
  for (i,j),v in np.ndenumerate(mat):
   ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if v>.43 else '#162833')
  ax.set(xticks=range(5),xticklabels=names,yticks=range(5),yticklabels=names,title=title,xlabel='模型输出',ylabel='实际新增的动作')
 fig.suptitle('未见人体 · 单独增加一项动作后，各输出的平均绝对变化（0–1）',fontsize=14)
 fig.savefig(out/'effects.png',dpi=128)
if __name__=='__main__':run()
