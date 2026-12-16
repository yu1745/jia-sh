from data import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import csv
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#d6dfe8','xtick.color':'#526277','ytick.color':'#33475b','font.size':11})
scores={r['name']:r for r in csv.DictReader(open(H/'test.csv'))}
ids=['whole','rvq','parts','refined','plus','cont','raw']
labels=['全身单词','全身分级量化','分部位 6 词','分部位 8 词','6 词 + 6 连续值','连续 PCA','原始骨架']
colors=['#a6b8ca','#a6b8ca','#cb7633','#3168bc','#00826c','#93aab6','#93aab6']
f=plt.figure(figsize=(12,7.3),facecolor='white')
f.text(.055,.932,'动作词表压缩后，六轴还能保留多少信息？',fontsize=20,color='#102f49',weight='bold')
f.text(.055,.883,'65 份留出 VMD   /   2,128 个四秒片段   /   直接输入动作数据，未经过视频识别',color='#526277')
for k,(col,title) in enumerate([('rot_deg','三维旋转误差（度）'),('depth_mm','前后位移误差（毫米）')]):
 ax=f.add_axes([.19+.413*k,.486,.36,.32])
 y=np.arange(len(ids))
 ax.barh(y,[float(scores[i][col]) for i in ids],color=colors,height=.58)
 ax.set_yticks(y,labels if not k else ['']*len(y));ax.invert_yaxis()
 ax.set_title(title,loc='left',size=12)
 ax.set_xlim(0,20 if not k else 210);ax.tick_params(length=0)
 ax.set_xticks([]);ax.spines['bottom'].set_visible(False)
 for i,key in enumerate(ids):
  v=float(scores[key][col]);ax.text(v+(.35 if not k else 4),i,f'{v:.2f}',va='center',color='#183950',size=10)
d=np.load(P/'cases.npz');ax=f.add_axes([.095,.108,.858,.254])
ax.set_title('30 秒回中后的归一化深度轨迹    /    VMD 10196，按真实深度振幅取中位样例',loc='left',pad=13,fontsize=12)
for k,c,l in [('parts',colors[2],labels[2]),('refined',colors[3],labels[3]),('plus',colors[4],labels[4]),('true','#192c41','原始目标')]:
 z=d[k][:,2];ax.plot(np.arange(len(z))/30,z,color=c,label=l,lw=1.25,ls='--' if k=='true' else '-')
ax.grid(axis='y',alpha=.15);ax.set_xlim(0,len(z)/30);ax.set_xlabel('时间（秒）')
ax.legend(frameon=False,ncol=4,loc='lower right',bbox_to_anchor=(1,.99),fontsize=8)
f.savefig(H/'compare.png',dpi=150)
