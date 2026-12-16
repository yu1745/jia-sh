# 冻结 ResNeXt 与 V-JEPA 的单独对照

[留出结果](results.md) · [相对差值](comparison.json) · [开发集曲线数据](resnext/history.json)

## 口径

这是独立小规模替换实验。主模型、选型和网页不变。三组均采用已有的 112 × 192 竖屏渲染、240 帧连续 RGB、8 秒窗口。原始语义标签和样本划分来自 semantic_v4，清洗权重来自 v4_data_audit。训练 1196 窗、开发 42 窗、测试 195 窗（65 个动作 × 3 套外观）。无新增机位、无真人训练或实测。本轮低分辨率数据和预训练起点与主线 224 × 384 的 V5 不同，结果不能直接外推。

- V-JEPA 2.1 ViT-B/16 使用已有冻结原始预训练特征，每窗按 4 个连续的 60 帧块前向，每对相邻 tubelet 做均值。复查训练、开发与测试跨外观共 6 个窗口，重新编码与缓存的特征余弦见 verification.json。
- ResNeXt-50 32×4d 使用魔搭 timm/resnext50_32x4d.a1_in1k，提交 6960747a0d3ded2779a2ab9dd31f9c9cb3b6d428，safetensors 格式，按 SHA-256 校验并严格加载。第三阶段输出 12 × 7 × 1024，第四阶段输出 6 × 4 × 2048。逐帧编码后每四帧平均，不使用分类器。第四阶段在通道映射后对空间网格做双线性上采样，适配同一预测头。三个模型都输出每窗 60 个时刻。第三阶段仅使用前三组残差层。
- 各组同种子重新初始化 V5 下游网络，共用空间卷积、时序卷积、双向 Transformer 和语义动作头。输入投影宽度及自监督重建的固定投影随编码器维度适配。仅用训练行估计特征均值和标准差。三组均训练 2500 步，batch 16，AdamW 峰值学习率 0.00053，EMA，固定随机种子，采用同一加权动作、六轴、时序、重建目标。
- 每 125 步在开发集上按 V5 预先规定的综合分选型，见 [评分代码](train.py)。以绝对激活 ≥ 0.35 且方向正确为命中。转身角度误差取真值偏航一秒净变化 ≥ 35° 的帧对，计算变化量的圆周误差。转身 F1 衡量是否识别转身激活及方向，两指标含义不同。
- 三组使用不同的空间采样和时间聚合，测到的是冻结特征在当前预测头上的适配效果。单种子实验，置信区间只反映舞蹈样本差异。未对任一编码器做额外微调。

## 复现

在项目根目录执行以下命令，复用现有 torch_cuda 环境、V4 数据、预训练 V-JEPA 缓存和项目本地代码。deep.py 将完整骨干的训练特征放在内存中，只落盘其测试特征。所有生成的缓存限于 work/resnext_probe，预测、曲线和最佳权重在本目录各组子目录下。重新生成完整特征和训练时建议顺序执行。

```powershell
conda activate torch_cuda
python outputs/resnext_probe/weights.py
python outputs/resnext_probe/verify.py
python outputs/resnext_probe/train.py vjepa
python outputs/resnext_probe/encode.py
python outputs/resnext_probe/train.py resnext
python outputs/resnext_probe/deep.py
python outputs/resnext_probe/compare.py
python outputs/resnext_probe/bench.py
python outputs/resnext_probe/report.py
```
