# 室内取景与手臂对照

合成训练画面一律保留场景。需要人物更小时增大相机视野或拉远镜头，禁止纯色底、纯色填边和缩略图贴底。旧灰底历史缓存保留作历史记录。重新生成 natural、extra4、temporal 使用带 _scene 后缀的新目录。本轮只使用 occlusion 独立缓存。历史遮挡诊断用的灰色遮罩与真人横竖比适配不作为合成训练样本。

在仓库根目录使用 torch_cuda 环境，运行以下脚本。

```powershell
python scripts/action_query/occlusion_data.py --audit
python scripts/action_query/occlusion_preview.py
```

查看 artifacts/action_query/occlusion/audit.jpg 及 pairs.jpg，检查躯干、袖口、手臂穿模、取景和脚部接地。通过后执行以下命令。

```powershell
python scripts/action_query/occlusion_data.py
python scripts/action_query/occlusion_fit.py
```

使用原始 V-JEPA B 特征和 natural/new11.pt 动作头。真人复核依赖 four_video.py 生成的原视频特征。训练 0–35 块共 432 个基础窗口，测试 48–55 块共 96 个基础窗口，测试人体 02 和 04。每组 160 步，同随机种子，同动作和取景索引。固定编码器，仅训练查询网络。取景按图像高度控制，实际身体截断位置由人体及动作决定。八种手臂姿态是几何近似，未模拟手部碰撞。没有把手部姿态类别直接当作遮挡标签。

metrics.json 各行视图顺序为原手势全景、原手势裁切、新手势全景、新手势裁切。动作列依次为扭胯、下蹲、摆臂、弯腰。召回和误报阈值为 0.35，正负各 24 个窗口。真人 CSV 记录窗口中心的原始幅度，不经过网页后处理。旧网页下蹲有独立头，不能直接比较。
