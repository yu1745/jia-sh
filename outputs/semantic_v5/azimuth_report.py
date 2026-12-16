from pathlib import Path
import json,numpy as np
H=Path(__file__).resolve().parent
r=json.loads((H/'random360/comparison.json').read_text())
models={'views':'正背面','four':'四机位','repeat':'四机位加原视角重复','random360':'四机位加随机角度'}
groups={'original':'原机位','opposite':'反向机位','oblique':'斜角机位'}
lines=['# 随机方位角与主动转身','',
    '[网页对照](../motion_review/index.html?azimuth=1#first) · [角度抽样](azimuth_sample.jpg) · [完整指标](random360/comparison.json) · [标签验证](azimuth_check.json)','',
    '固定相机拍摄同一动作。V5 四机位训练池的 1727 个窗口保留，给其中的 110 个动作增加 192 个固定机位。以共同转身激活及一秒净角度变化选取重点窗口，覆盖整个圆周。40 段各加三个角度，2 段各加两个，68 段各加一个。原视角重复组复用完全相同的窗口顺序和动作标签，新增位置放回原渲染。相机转动后同步重算位移和朝向，必要时调整构图、视场以保留全身。','',
    '两组延续相同的 V4 第 2125 步权重，空间与时序网络共同训练 1500 步，V-JEPA 维持冻结，每批 16 窗中 4 窗来自新增池。各组以相同的开发集综合分规则选取快照。单个随机种子。按 65 个留出动作 ID 聚类，原机位有三套外观，反向、斜角各一套。斜角为相对原机位 ±45°、±135° 再随机偏移不超过 12°。每舞只测一个斜角，未对同一片段遍历整个圆周。','',
    '## 主要指标','',
    '转身误差统计真值一秒净偏航变化绝对值达到 35° 时，模型预测变化与真值变化的环形绝对误差。偏航 MAE 统计所有帧。F1 使用 0.35 阈值并要求方向正确。','',
    '|训练组|选中步数|机位|偏航 MAE|转身误差|偏差超过 90°|转身 F1|水平扭胯 F1|扭胸 F1|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
for g,title in groups.items():
    for m,label in models.items():
        a=r['results'][m][g];q=a['actions']
        lines.append(f"|{label}|{r['dev'][m]['step']}|{title}|{a['axes'][5]:.2f}°|{a['yaw_motion_turning']:.2f}°|{a['flip_rate']:.2%}|{q['turn']['f1']:.3f}|{q['hip_twist']['f1']:.3f}|{q['chest_twist']['f1']:.3f}|")
lines+=['','## 转身误差的配对比较','','负值表示随机角度组误差较低。区间按动作 ID 重采样 5000 次，反映舞蹈样本差异，无法覆盖训练随机性。相同动作有连续帧，按整舞重采样以避免把帧数当成独立样本数。','',
    '|相对基准|机位|差值|95% 区间|改善的舞蹈数|','|---|---|---:|---:|---:|']
for m in ['four','repeat']:
    for g,title in groups.items():
        u=r['random_minus'][m][g]['turn'];lo,hi=u['ci95']
        lines.append(f"|{models[m]}|{title}|{u['difference']:+.2f}°|[{lo:+.2f}°, {hi:+.2f}°]|{u['better']}/{u['n']}|")
lines+=['','## 真人复核','','激活不等同于识别准确率。数值为韩舞视频水平扭胯的平均绝对激活，黑裙列为五个侧送胯参考时刻超过 0.35 的数量。','','|训练组|正面 3–10 秒|放手后 11–16.5 秒|背面 20–24 秒|背面 27–32 秒|黑裙侧送胯|','|---|---:|---:|---:|---:|---:|']
for m,path in [('views',H),('four',H/'four'),('random360',H/'random360')]:
    a=json.loads((path/'real_summary.json').read_text())
    row=a['hip']['v5']
    hits=int((np.abs(np.array(a['occlusion']['v5']['peaks'])[:,0])>=.35).sum())
    lines.append('|'+models[m]+'|'+ '|'.join(f'{row[k][1]:.3f}' for k in ['90','330','600','810'])+f'|{hits}/5|')
(H/'azimuth_results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[-20:]))
