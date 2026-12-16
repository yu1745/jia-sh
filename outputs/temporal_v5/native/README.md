# 室内渲染与落地检查

原生 OpenGL 管线默认用 `Renderer().render(recipe)`，每个窗口返回 240 帧 RGB，形状为 240 × 384 × 224 × 3，左右各含 4 像素灰色填充。只支持当前固定水平机位的全幅窗口。视频编码只用于对照页。训练路径直接回读 RGB，不经过视频文件。

## 复现

使用项目的 torch_cuda 环境、可用的 OpenGL 4.3 驱动和 PATH 中的 FFmpeg。除了项目原有 NumPy、SciPy、OpenCV，还需要 moderngl 5.12.0 和 glcontext 3.0.0。本机在 `cache/runs/native_render/deps` 加载这两个依赖。使用现有 `outputs/factorial_v5/dataset.py` 中的配方、本地 Rocketbox 模型和 sixh 动作数据。对照页左侧还需要原始 portrait 背景。

在项目根目录执行以下命令。两条命令均不启动视觉编码器或训练。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python -B outputs/temporal_v5/native/check_rooms.py
python -B outputs/temporal_v5/native/preview.py
```

- 打开 `preview/index.html`，对照窗口 0、1433、102 和 1389 在每个房间的表现。画面左侧由 `Renderer(indoor=False)` 还原旧窗帘，右侧使用室内场景和校正。左右使用同一条视频轨道以保持同步。跳跃样本从最高点前约 0.8 秒开始。画廊导出不改变训练配方。
- `rooms_check.json` 记录全量窗口的脚底计算和抽样渲染检查。耗时是预热后 16 个窗口的渲染加回读平均值，不包含视觉编码或训练。原窗帘复现测试仍用 `bench.py ref` 和 `check_native.py`。
- `cache/runs/native_render/contact_review.json` 列出任一帧高度或脚部目标校正超过 15 厘米，或相邻两帧高度校正变化超过 7.5 厘米的窗口，帧号从零开始。这是复查提示，未自动剔除样本。

## 场景与脚底

`rooms.setting` 用配方的 seed、bgseed、theta 派生固定随机种子。八种布局包括砖墙厂房、把杆舞房、木格栅房、灯带舞室、客厅、画廊、体育馆、休息室。房间朝向、尺寸、摆设、材质和灯光随配方变化。每次渲染同一个窗口时场景固定。可用 `dict(recipe, room='ballet')` 强制选择布局。旧配方的 bg 字段只在原始流程中起作用。

房间使用与人物相同的焦距、机位高度和地平面。静态几何每个窗口绘制一次。每帧重算人物投影和粗略的地面倒影，限制在地面可见区域。四个鞋跟、前掌采样区域提供接触阴影。根据两脚运动目标和蒙皮顶点估算支撑与腾空，整体沿竖直方向平移骨架。未修改源动作、相机和训练标签。

个别片段的两脚目标相对髋部有很大的共同水平偏移。若两腿同时超过腿长的 108%，且两脚向同侧超出 16 厘米，先渐进缩小共同偏移，再解算膝盖和足部。保持两脚相对间距和高度。窗口 1389 是典型例子。统计表中的 before_stance_mm 指完成这一步之后、竖直校正之前的绝对鞋底偏差。

支撑帧的校正后高度为零是几何约束，无法证明支撑判断正确。脚部目标异常、地板动作、双脚离地时长及横向滑脚仍需要目测。场景没有物理碰撞或全局光照。新背景在真人视频上的泛化收益尚未测量。

## 缓存版本

`outputs/semantic_v6/visual` 的缓存和训练产物按 `indoor01` 隔离。manifest 记录源文件哈希、每个窗口的布局和种子。旧 `native01` 缓存与冻结检查点保持不动。旧编码器结果不能和换过背景的新结果直接归因于编码器大小。
