from pathlib import Path
import numpy as np,csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
H=Path(__file__).resolve().parent
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
def table(f):return list(csv.DictReader((H/(f+'.csv')).open()))
seeds=['551','907','177']
colors=['#556276','#B75C1F','#176BA2','#00836E']
names=['A   时序卷积','B   加厚共享头','C   Transformer','D   独立双头']
ink='#1b2b40'
def design(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelcolor='#53657a',labelsize=10)
    ax.set_axisbelow(True)
fig=plt.figure(figsize=(13,8),facecolor='white')
fig.text(.05,.94,'六轴直出   /   架构消融',fontproperties=bold,fontsize=21,color=ink)
fig.text(.05,.892,'上排越低越好。空心点为三个种子的结果，实心点为均值。下排为两支舞各自纵深变化最大的测试窗口。',fontproperties=font,fontsize=12,color=ink)
g=fig.add_gridspec(2,6,left=.16,right=.966,top=.80,bottom=.14,wspace=.75,hspace=.65)
data=table('groups')
for j,(key,title) in enumerate([('rot','三维旋转误差  (°)'),('xyz','归一化 XYZ 误差'),('depth','归一化纵深误差')]):
    ax=fig.add_subplot(g[0,j*2:j*2+2]);design(ax)
    ax.set_title(title,loc='left',fontproperties=bold,color=ink,fontsize=13,pad=12)
    vals=np.array([[float(r[key]) for r in data if r['model']==m and r['subset'] in seeds] for m in 'ABCD'])
    a,b=vals.min(),vals.max()
    ax.set_xlim(a-.12*(b-a),b+.42*(b-a));ax.set_ylim(-.5,3.5)
    ax.set_yticks(range(4),names[::-1] if j==0 else ['']*4,fontproperties=font,fontsize=11)
    for i,(v,c) in enumerate(zip(vals,colors)):
        y=3-i
        ax.plot([min(v),max(v)],[y,y],lw=2,color=c,alpha=.55)
        ax.scatter(v,[y]*3,edgecolors=c,facecolors='white',s=42,zorder=3)
        ax.scatter(v.mean(),y,color=c,s=62,zorder=4)
        ax.text(b+.1*(b-a),y,format(v.mean(),'.2f' if j==0 else '.3f'),va='center',color=c,weight='bold',fontsize=11)
    ax.grid(axis='x',color='#e5ebf1');ax.locator_params(axis='x',nbins=4)
clips=json.loads((H.parent/'portrait_gpu/jobs.json').read_text())[16:48]
for j,k in enumerate([12,15]):
    ax=fig.add_subplot(g[1,3*j:3*j+3]);design(ax)
    def truth(c):
        p=np.load(H.parent/f'labels/{k}.npz')['position'][c['start']:c['start']+100]*.105
        d=p[:,0]*np.sin(c['theta'])-p[:,2]*np.cos(c['theta'])
        return d-d[0]
    peak,i=max((np.abs(truth(c)).max(),i) for i,c in enumerate(clips) if c['id']==k)
    t=np.arange(100)/30
    ax.set_title(f'VMD {k}    窗口 {i}    真值峰值 {peak*100:.1f} cm',loc='left',fontproperties=bold,fontsize=12,color=ink,pad=12)
    ax.plot(t,truth(clips[i])/peak,color='#142536',lw=2.6,label='VMD 真值',zorder=4)
    for m,c in zip('ABCD',colors):
        a=np.array([np.load(H/f'{m}{s}.npz')['p'][[i,i+32],:,0] for s in seeds]).mean((0,1))
        ax.plot(t,a,lw=1.6,color=c,label=m)
    ax.grid(color='#e5ebf1');ax.set_ylim(-1.1,1.1);ax.set_xlim(0,3.3)
    ax.set_xlabel('时间（秒）',fontproperties=font,color=ink)
    if not j:ax.set_ylabel('归一化纵深',fontproperties=font,color=ink)
fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,prop=font,bbox_to_anchor=(.55,.032))
fig.text(.16,.015,'曲线按三个种子、两种外观取平均，仅作示例。误差按每次独立预测统计。',color='#526179',fontproperties=font,fontsize=10)
fig.savefig(H/'comparison.png',dpi=145)
