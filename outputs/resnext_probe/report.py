from pathlib import Path
import json
H=Path(__file__).resolve().parent
def load(file):
    return json.loads((H/file).read_text(encoding='utf8'))
tags={'vjepa':'V-JEPA 2.1 ViT-B/16','resnext':'ResNeXt-50 第三阶段','resnext4':'ResNeXt-50 第四阶段'}
tests={k:load(k+'/test.json') for k in tags}
runtime=load('latency.json')
delta=load('comparison.json')
lines=['# ResNeXt 替换实验','','[训练与复现](README.md) · [逐舞配对区间](comparison.json) · [编码器测速](latency.json)','','## 未参与训练与选型的 195 个窗口','',
'|编码器|选中步数|偏航 MAE|转身误差|偏差超过 90°|32 项平均 F1|转身 F1|水平扭胯 F1|扭胸 F1|侧送胯 F1|单侧提胯 F1|',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for k,n in tags.items():
    a=tests[k]
    row=[n,str(a['step']),f"{a['axes'][5]:.2f}°",f"{a['yaw_motion_turning']:.2f}°",f"{a['flip_rate']:.2%}",f"{a['macro']:.3f}"]
    row.extend(f"{a['actions'][name]['f1']:.3f}" for name in ['turn','hip_twist','chest_twist','hip_side','hip_hike'])
    lines.append('|'+'|'.join(row)+'|')
lines+=['','## 六轴绝对误差与开销','','位移采用 V4 的归一化语义单位。测速仅含 GPU 上的输入归一化、冻结编码器和特征池化，使用相同的 240 帧窗口，CUDA Graph 预热后取 20 次中位数，不含解码、传输和动作预测头。','',
'|编码器|X|Y|Z|横滚|俯仰|偏航|编码时间|每窗特征|训练参数|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for k,n in tags.items():
    a=tests[k];r=runtime[k]
    parts=[n]+[f'{z:.4f}' for z in a['axes'][:3]]+[f'{z:.2f}°' for z in a['axes'][3:]]+[f"{r['median_ms']:.1f} ms",f"{r['cache_mib']:.2f} MiB",str(a['parameters'])]
    lines.append('|'+'|'.join(parts)+'|')
lines+=['','## 相对 V-JEPA 的配对差值','','角度差值为负表示误差下降，F1 差值为正表示改善。以 65 个舞蹈 ID 为重采样单位，同一舞蹈的外观和帧保留在一起。区间未包含不同训练种子的波动。','',
'|编码器|指标|差值|95% 区间|','|---|---|---:|---:|']
for k,row in delta.items():
    for key,v in row.items():
        lo,hi=v['ci95']
        lines.append(f"|{tags[k]}|{key}|{v['delta']:+.3f}|[{lo:+.3f}, {hi:+.3f}]|")
(H/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[:20]))
