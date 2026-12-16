from pathlib import Path
import csv,collections
p=Path('outputs/training/mining/round2')
rows=list(csv.DictReader((p/'verified.csv').open(encoding='utf-8-sig')))
print('rows',len(rows),'blobs',len(set(r['sha'] for r in rows)))
lines=['# 原始舞蹈 VMD 第二轮独立来源核验','','14 个公开仓库中下载 89 个来源条目，其中 88 个唯一 Git Blob，共 766 MB。89 条均通过六轴解析。15 条与既有池接近，3 条与同批更早条目接近，另 19 条存在缺失或静态骨骼等问题。余下 52 份通过技术筛查，按 30 fps 约 133.2 分钟，含 14 份两分钟循环步法。**52 份不代表 52 支独立编舞，尚无一份已核实可供本项目训练。**','','[逐条报告](verified.csv) 记录固定版本的公开文件链接、Git Blob、六轴哈希和最相似旧样本。文件只保存在本机审核区，未进入训练。仓库可公开读取，代码许可证未必覆盖各作者的舞蹈资产。各来源均需核对动作作者和训练授权，暂不授权再发布。','','| 公开仓库 | 来源条目 | 技术通过 | 重复或近似 | 其他复核 |','|---|---:|---:|---:|---:|']
for repo,n in collections.Counter(r['repo'] for r in rows).most_common():
 c=collections.Counter(r['status'] for r in rows if r['repo']==repo)
 lines.append(f"| [{repo}](https://github.com/{repo}) | {n} | {c['technical_pass']} | {c['duplicate']} | {c['review']} |")
lines.extend(['','## 复核口径','','[check.py](check.py) 对比运行时 227 份旧样本和批内前序项。检测左右腕、肘、腿、足 IK 和上下半身的有效运动，要求活动帧不少于 300 帧。截取有效区间并采样 192 帧，比较去均值的旋转与足 IK 序列，余弦相似度超过 0.72 标记为近似。该方法可能漏掉镜像、不同剪辑或同曲异版，也可能合并相似步法。[verify.py](verify.py) 增加六轴提取、位移链、数值范围、跳帧与六轴哈希检查。运行需从项目根目录执行，旧库变化会影响筛查结果。','','## 目录索引，未计入下载量','','[目录清单](index.csv) 及 [分库统计](repositories.csv) 另列 Carlutic 公开仓库。第一轮索引抓取 16–54 中 38 份目录，53 遇到 API 限流，未获取。排除成人分组及非主动作，路径和 Git Blob 初筛后保留 2,750 条普通待审项、369 条游戏来源待审项、245 条作者来源待审项。索引不代表已下载、通过骨架验证或已获训练许可。应先排除含 natsumisan 的文件，作者的[配布规则示例](https://www.patreon.com/natsumisan/shop/mmd-motion-unis-curious-natsumisan-ver-501002)限制转发与商用，其他作品需分别核验。'])
(p/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
