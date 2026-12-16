# 舞蹈动捕与人体骨骼数据源

核验日期为 2026 年 12 月 16 日。目标是从真实运动中提取连续的部位动作属性，再让单目视频编码器预测这些属性。下文将传感器动捕、无标记多机位重建和仅有动作的资料分开，避免把同一来源的拟合误差当成独立验证。

## 推荐顺序

1. **先验证真人视频和方向标签。** 用 MADS 的街舞和爵士舞，保留其余画面作为跨视角测试。它有独立光学动捕、三机位真人画面和逐机位标定，适合查左右翻转、转身方向和时间错位。两名舞者不足以衡量广泛泛化。
2. **先学动作属性时优先用 Motorica。** 统一 BVH 骨架可直接读取关节旋转。第二批接 FineDance，检验同一组动作属性是否能跨骨架复用。
3. **补配对视频。** DanceDB 可按条选取 BVH 和拍摄视频，先检查对时。EMOKINE 有 63 个短片，适合快速验证接口。扩大真人视频规模时另接 AIST++，单独记录它的多视角拟合标签来源。

## 有实拍视频与传感器动捕

### [MADS 主页](https://visal.cs.cityu.edu.hk/research/mads/) · [格式说明](https://visal.cs.cityu.edu.hk/static/downloads/MADS/README.txt) · [论文 §3.2–3.3](https://visal.cs.cityu.edu.hk/static/pubs/journal/ivc17-mads.pdf)

- 两位舞者，Hip-hop 与 Jazz 各 6 段。多视角组为 3 路 1024×768 彩色视频，15 fps。约 5.3 万帧和 24 GB 是包括武术、运动、深度组的全库规模。
- Motion Analysis 的 7 台红外相机追踪身体标记点，动捕原始频率为 60 Hz。RGB 各机位同步，动捕与视频通过事后降采样及估计时间偏移对齐。先按交付的对应帧读取，避免再除以四。
- `*-GT.mat` 提供世界系 19 关节，`*-Calib-CamN.mat` 提供相机参数。含 NaN 的帧依官方说明排除。可从髋、肩和躯干长轴提取朝向，从上下肢方向提取肘膝弯曲。没有完整关节扭转标签。
- 已核对[官方网盘目录](https://drive.google.com/drive/folders/0B0AquUC4V8cFU2otR3l3WWRUVVk?resourcekey=0-KC-rxBAHiIIpylFRCTESNQ&usp=sharing)内有 `MADS_multiview.z01` 至 `.z10` 及 `.zip`，只做 RGB 配对可先取这 11 个分卷，不用取深度组。页面未列申请步骤，README 要求引用，未查到明确的商业授权。

### [UCY DanceDB 按表演下载](https://dancedb.cs.ucy.ac.cy/main/performances) · [设备说明](https://dancedb.cs.ucy.ac.cy/main/labinfo)

按官网三个公开表格的下载列逐行统计，排除 AMASS 的 SMPLr 渲染视频。数量代表列有文件的表演条目，未逐条解码或验证同步。

| 类别 | 列有 BVH | 同时列有 MP4 或 M4V |
|---|---:|---:|
| 当代舞 | 134 | 117 |
| 希腊和塞浦路斯舞蹈 | 29 | 29 |
| 其他表演 | 19 | 9 |
| 合计 | 182 | 155 |

动作文件有 BVH、C3D，部分还有 FBX。实验室具备 PhaseSpace 主动光学、OptiTrack 等设备，现有同步采集能力不能证明历年全部表演都按帧对齐。未发现统一相机标定文件，建议先做不依赖相机标定的关节夹角、肩胯相对扭转。原始条目有下载按钮，AMASS 列需单独注册。原站许可限非商业科研、教育或艺术使用，限制再分发和商业训练。

### [EMOKINE 下载](https://zenodo.org/records/7821844) · [研究方法](https://link.springer.com/article/10.3758/s13428-024-02433-0) · [元数据](https://zenodo.org/api/records/7821844)

1 名舞者、63 个短片。Xsens 惯性动捕 MVNX 为 240 Hz。论文列出真人视频采集 50 fps、输出 25 fps。Zenodo 公开单包约 1.67 GB，标记 CC BY 4.0。实查 ZIP 目录有 63 份 MVNX、63 段脸部模糊的 FLD 真人视频、每段 8 份 CSV，包括关节位置、方向、角速度、脚接触等。

可按 `seq1_neutral` 之类的键配对 `Stimuli/FLD/FLD_seq1_neutral.mp4` 和 `Data/CSV/CSV_seq1_neutral/`。先验证裁剪与起始时间。包内 README 说明 `CamPos` 对应点光展示 PLD 的渲染相机，不能直接用作真人 FLD 相机外参。单舞者只适合作为流程测试或独立小样本。

## 有实拍视频，多相机拟合得到动作

| 数据源 | 内容与优先用途 | 获取及限制 |
|---|---|---|
| [AIST++](https://google.github.io/aistplusplus_dataset/) · [下载与格式](https://google.github.io/aistplusplus_dataset/download.html) | 1,408 套动作，10 个舞种，9 视角。视频重建的 COCO 17 点、SMPL 姿态、位移和相机内外参。适合训练视觉分支及跨视角一致性。按官方要求转精确 60 fps，排除 `ignore_list.txt`。 | 视频来自 AIST Dance DB，使用前按[条款](https://aistdancedb.ongaaccel.jp/terms_of_use/)填申请表。研究免费，产品或服务使用相关成果另需商用许可。可用脚本选取子集。仅动作包 306 MB、相机 19 KB，均不含视频。 |
| [E2-Create Motion Bank](https://zenodo.org/records/7031672) · [元数据](https://zenodo.org/api/records/7031672) | 6 位专业独舞者，4 类任务。压缩包说明列出 Captury 多机位采集，29 关节 BVH/FBX 50 fps，正面真人视频 1080p 50 fps。`Unusual_Poses` 还附 12 路去畸变的采集视频及 2D 骨架，适合交叉肢体、低姿态等动作。未确认正面视频逐帧对齐。 | 公开单包约 52.5 GB。ZIP 目录有 24 个正面视频、72 个额外机位视频，27 个 BVH 包含处理版本。**授权有冲突**，Zenodo 元数据写 CC BY 4.0，包内 `Docs/Readme.odt` 写 CC BY-NC-SA。采取更严格的非商用范围，商用前需核实。 |

E2-Create 的格式说明来自包内 `Docs/mocap_file_formats.odt`，BVH 旋转顺序为 ZXY。AIST++ 的 `cAll` 序列对应相同表演的 `c01` 至 `c09`，划分训练和验证时必须按表演分组，不能把九个机位计成九份独立动作。

## 主要供应人体骨骼序列或关节旋转

| 数据源 | 动作与格式 | 获取及用途 |
|---|---|---|
| [Motorica Dance Dataset](https://github.com/simonalexanderson/MotoricaDanceDataset) | 6 小时、8 舞种。17 台 OptiTrack Prime41，光学标记点 120 Hz，统一重定向为一套 BVH 骨架。 | 官方仓库内有数据下载链接。研究使用，商业训练需事先书面许可。适合第一版关节角、角速度提取。统一骨架限制体型多样性。 |
| [FineDance](https://github.com/li-ronghui/FineDance) · [论文](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_FineDance_A_Fine-grained_Choreography_Dataset_for_3D_Full_Body_Dance_Generation_ICCV_2023_paper.pdf) | Vicon 光学动捕。论文总量 14.6 小时，仓库公开部分 7.7 小时。SMPL-H 的 `motion/*.npy` 前 3 列为平移，其后是姿态，含手部。 | Google Drive 或百度网盘。[非商业许可](https://github.com/li-ronghui/FineDance/blob/main/LICENSE)。适合扩展舞种和手部，官方数据目录未列配对真人 RGB。 |
| [AMASS](https://amass.is.tue.mpg.de/) · [数据工具](https://github.com/nghorbani/amass) | 汇总多个动捕库，官网列 40+ 小时、300+ 人、11,000+ 动作。将光学标记点拟合为带体型与关节旋转的人体参数。 | 需注册并遵循[非商业许可](https://amass.is.tue.mpg.de/license.html)。适合通用人体动作预训练。与 UCY DanceDB、CMU 等来源存在重叠，按原始动作去重。 |
| [LaFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | 5 人、77 个 BVH 序列，30 fps，约 4.6 小时。 | 官方仓库提供文件和读取程序，CC BY-NC-ND 4.0，注意不得公开分享改编材料。可补充转身、跨步及动作过渡。 |
| [CMU Graphics Lab](http://mocap.cs.cmu.edu/) | 2,605 次记录，ASF 描述个体骨架，AMC 存储对应动作通道。 | 官网列免费研究使用，要求勿爬站，优先使用 FAQ 的打包文件。适合检查不同人、不同骨长下的角度一致性。 |
| [CoMPAS3D](https://huggingface.co/datasets/Rosie-Lab/compas3d) | 18 人、约 3 小时双人萨尔萨，Vicon 120 Hz 动捕后拟合 SMPL-X，NPZ。 | CC BY-NC 4.0，音轨权利另计。附带的 MP4 是配乐的 SMPL-X 渲染，只列入动作来源。 |

## 怎样接入抽象动作属性

- **关节运动、体型和带皮肤的人体模型分开管理。** BVH 或 ASF/AMC 描述骨骼层级、骨长与动作通道。SMPL 系列参数可包含体型和姿态，需对应的人体模型文件才能生成网格。带蒙皮的角色另有网格、绑定权重，外观还需服装与材质。大量动作片段不代表有同样多独立人体外观。
- **两种入口共用一套属性。** BVH、SMPL 等先按各自的静止姿态、轴向、旋转顺序做正向运动学。MADS 一类 3D 关节序列直接构造单位骨段方向。最终保留夹角、相对朝向、变化率和有效性掩码，避免把原始 XYZ 放入学生的回归目标。
- **明确哪些属性能观测。** 肘膝弯曲、腿间夹角、肩胯相对扭转可由位置计算。仅靠两个端点无法恢复绕单根长骨的轴向扭转，缺失时用掩码。演员朝哪个机位由世界系躯干方向和相机旋转共同决定，未标定素材优先用来学习内部动作。
- **评估分层。** 同一表演的不同机位、切片和清理版本视作一组。先按舞者或表演划分，再做滑窗。分别报告硬件动捕与多视角拟合的数据结果，检查视频开头、中段和尾部的动作峰值偏移，防止固定偏差或帧率漂移。

本次只核验公开页面、论文、下载目录、部分压缩包的索引和说明，没有下载完整数据集、提交申请或运行训练。目录有文件不保证每条完整可读。授权摘要以链接指向的原条款为准。
