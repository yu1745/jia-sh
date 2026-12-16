from pathlib import Path
import numpy as np,csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
H=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((H/(name+'.csv')).open()))
def write(name,keys,items):
    with (H/(name+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(keys);writer.writerows(items)
modes=['base','wide_data','large']
titles=['210 万参数 · 9 份 VMD','210 万参数 · 105 份 VMD','2,567 万参数 · 105 份 VMD']
seeds=['','907','177']
summary=read('summary')
windows=read('windows')
metrics=list(summary[0])[6:]
def vector(row):return np.array([float(row[k]) for k in metrics])
items=[]
arrays=[]
for mode in modes:
    names=[mode+s for s in seeds]
    for subset in ('all','active','small','vmd12','vmd15','original','alternate'):
        rows=[r for r in summary if r['name'] in names and r['subset']==subset]
        assert len(rows)==3
        values=np.stack([vector(r) for r in rows])
        items.append([mode,subset,rows[0]['windows'],*values.mean(0)])
        if subset=='all':print(mode,np.round(values.mean(0),4))
    arrays.append(np.array([[vector(r) for r in windows if r['name']==n] for n in names]).reshape(3,2,32,-1))
write('mean',['model','subset','windows']+metrics,items)
pairs=[]
for i,j in [(0,1),(1,2),(0,2)]:
    for m in ['token_mae','joint_mm','depth_mm','hip_depth_mm','xyz_mm','velocity_mae']:
        a,b=[arrays[k][...,metrics.index(m)] for k in (i,j)]
        d=b-a
        pairs.append([modes[i],modes[j],m,d.mean(),d.mean()/a.mean()*100,*d.mean((1,2)),(d.mean((0,1))<0).sum()])
write('changes','base candidate metric delta percent seed551 seed907 seed177 improved_windows'.split(),pairs)
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
colors=['#58667a','#1474ac','#008568']
ink='#1b2b40'
fig,axs=plt.subplots(2,2,figsize=(12,7.6))
fig.subplots_adjust(left=.085,right=.963,top=.81,bottom=.105,hspace=.50,wspace=.21)
fig.text(.06,.935,'连续动作 Token   /   数据与模型扩容',fontproperties=bold,fontsize=20,color=ink)
fig.text(.06,.883,'上排为验证集学习曲线，下排为测试集结果。曲线与柱高均为三次训练的平均值，圆点标出单次测试结果。',fontproperties=font,fontsize=11,color=ink)
for col,key in enumerate(['joint_mm','depth_mm']):
    for row in [0,1]:
        ax=axs[row,col]
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelcolor='#52647a',labelsize=9)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#e4e9ef')
        ax.set_title([['局部关节误差','身体中心纵深误差'],['局部关节误差','胯部纵深误差']][row][col]+'  (mm)',loc='left',fontproperties=bold,fontsize=12,color=ink,pad=10)
        if row==0:
            for m,t,c in zip(modes,titles,colors):
                traces=[read(m+s) for s in seeds]
                x=[int(r['step']) for r in traces[0]]
                y=np.array([[float(r[key]) for r in log] for log in traces])
                ax.plot(x,y.mean(0),color=c,label=t,lw=2,marker='o',ms=4)
            ax.set_xlabel('主训练步数',fontproperties=font,color=ink)
            if col==0:ax.legend(prop=font,frameon=False)
        else:
            metric='hip_depth_mm' if col else 'joint_mm'
            for i,(a,c) in enumerate(zip(arrays,colors)):
                z=a[...,metrics.index(metric)].mean((1,2))
                ax.bar(i,z.mean(),width=.52,color=c,alpha=.84)
                ax.scatter(i+np.array([-.10,0,.10]),z,color=ink,s=23,edgecolors='white',linewidth=.7,zorder=3)
                ax.text(i,z.max()*1.04,f'{z.mean():.2f}',ha='center',color=ink,weight='bold')
            ax.set_xticks(range(3),['小模型 / 原数据','小模型 / 扩容','大模型 / 扩容'],fontproperties=font)
            ax.set_ylim(0,ax.get_ylim()[1]*1.18)
            if col:
                zero=arrays[0][...,metrics.index('zero_hip_depth_mm')].mean()
                ax.axhline(zero,color='#ae5932',linestyle='--',linewidth=1.2)
                ax.text(.99,.93,f'虚线为零位移基线 {zero:.2f} mm',transform=ax.transAxes,ha='right',fontproperties=font,color='#ae5932')
fig.savefig(H/'scaling.png',dpi=145)
