# ScaleNav 标注、场景与导航网格

在本仓库根目录执行。将 `SCALENAV_ROOT` 设为 [ScaleNav 固定提交](https://github.com/MachEmbodied/ScaleNav/tree/40b74e2e83948d76623d17067d7644a46a6d08dc) 的路径。数据命令使用 Python 3.11 以上、NumPy 和 curl，网格需要 Shapely 2，物体标签需要 SciPy。下载、解包与转换均可在 CPU 上完成。将工作目录和缓存置于数据盘。

```bash
export SCALENAV_ROOT="$NAV_ROOT/refs/ScaleNav"
python -m scale_nav.data "$SCALENAV_ROOT"
python -m scale_nav.assets navmeshes --source "$SCALENAV_ROOT" --output "$NAV_ROOT/data"
export SCALENAV_NAVMESHES="$NAV_ROOT/data/navmeshes"
python -m scale_nav.data "$SCALENAV_ROOT" --navmeshes "$SCALENAV_NAVMESHES"
python -m pytest -q tests/test_data.py tests/test_navmesh.py
```

第一条命令校验仓库标注哈希、切分、位姿与动作。第二条下载 45 个 HabitatGS-LN 导航网格。带 `--navmeshes` 的审计会额外验证全部网格的字节数、SHA-256、起终点楼层与路径可达性。上述两项环境变量允许 pytest 运行对应的集成测试。

## 选取数据

| 命令模式 | 下载内容 | 注意事项 |
|---|---|---|
| `public` | 38 个示教场景的视觉与导航网格、6 个评测场景的视觉、全部 45 个评测网格 | 视觉资产清单见 [public_scenes.json](../scale_nav/public_scenes.json) 和上游评测标注。缺少物体实例标签 |
| `full` | 全部 650 个示教场景、45 个 HabitatGS-LN 评测场景与标签，另取可用的 38 + 45 个网格 | 需要已获 InteriorGS 访问权限的 HF 账号及上游转换工具。其余示教场景没有随此流程提供碰撞网格 |
| `internet` | [ScaleNav-Data](https://huggingface.co/datasets/Yangyihui/ScaleNav-Data) 媒体包及索引 | 默认 18,249 条无动作段，指定 `--smoke` 取 17 段、14 个视频。无导航动作监督 |

```bash
# 先取一组可运行的公开场景
python -m scale_nav.assets public --source "$SCALENAV_ROOT" --output "$NAV_ROOT/data" \
  --scene 0042_839881 --scene 0047_839892 --scene 0088_839961
# 其余公开场景与检查
python -m scale_nav.assets public --source "$SCALENAV_ROOT" --output "$NAV_ROOT/data" --workers 4
python -m scale_nav.assets public --source "$SCALENAV_ROOT" --output "$NAV_ROOT/data" --verify-only

# 独立的无动作视频
python -m scale_nav.assets internet --source "$SCALENAV_ROOT" --output "$NAV_ROOT/data" --smoke
python -m scale_nav.assets internet --source "$SCALENAV_ROOT" --output "$NAV_ROOT/data"
```

`--scene` 可重复。公开下载按固定 revision 读取，以 `.part` 续传，哈希通过后改名。若已有文件校验失败，检查并移走报错文件再重试。`--verify-only` 仅检查本地现有文件。Internet 包保存在 `data/internet/`，解包调用上游 `prepare_internet` 校验片段与标注，输出 `data/internet/{smoke,full}/`。这两个目录均使用原始 goto 指令。

公开示教集合取训练标注与 [RukawaY/gs_scenes](https://huggingface.co/datasets/RukawaY/gs_scenes/tree/9ea47e0f108f4d57db1087ab1468f320e729e72f) 的交集，37 个训练场景含 272 条示教，验证场景 `0047_839892` 含 8 条。保留 ScaleNav 的划分。此集合的未压缩 PLY 与官方训练包的转换结果可能存在差异，不可视为全量复现。公开评测视觉采用上游指定的另一 revision，并以评测标注哈希校验。可独立计分的门口任务为 `0088_839961/base_mixed_v4__seg_00001`，它使用目标点测地距离。物体任务需要实例轮廓。

## 授权后的完整场景准备

先按 [InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS) 的要求获取访问权限，并阅读 [ScaleNav 对各数据源的说明](https://github.com/MachEmbodied/ScaleNav/blob/40b74e2e83948d76623d17067d7644a46a6d08dc/docs/DATA.md#upstream-access-and-terms)。场景与媒体保留在本地数据目录，不提交到 Git。使用独立输出目录，避免混入公开替代 PLY。下面使用安装了 `huggingface_hub` 的环境和 Node.js 22。

```bash
hf auth login
npm install --prefix data/splat-tools @playcanvas/splat-transform@3.10.1
export PATH="$PWD/data/splat-tools/node_modules/.bin:$PATH"
python -m scale_nav.assets full --source "$SCALENAV_ROOT" --output data/official --scene 0003_839989
python -m scale_nav.assets full --source "$SCALENAV_ROOT" --output data/official
```

下载器把原始 InteriorGS 文件放入 `interiorgs/`。训练 PLY 采用上游 `splat-transform ... --rotate 90,0,0`，转换成 Habitat Y-up。训练 PLY 旁的 `.sha256` 是本地转换后的校验值，用于后续检测文件变化。评测 PLY 采用上游 `reconstruct_runtime_gs` 或指定的现成文件，按官方 SHA-256 验证。渲染输入为 `scenes/<scene>.gs.ply`，碰撞网格为 `navmeshes/<scene>.navmesh`，评测物体标签为 `labels/<scene>.json`。

## 数据契约与审计结果

- 读取 `load_episodes(root, split="train", subset="full", instructions="goto")`。可选 `split` 为 `train/val/all`，`subset` 为 `full/smoke`，指令为 `goto/diverse/diverse_iv`。官方 smoke 四条均来自 `0003_839989`。保留原始 key 和 packed offsets，按场景、key 排序。每条 N 帧、N−1 个动作，4 Hz，最后一帧没有下一步动作。
- 训练与验证按 618 和 32 个场景隔离，各 2,460 和 140 条示教。原始 `positions` 是 Habitat XYZ，包含高度。`quats` 是 WXYZ。动作按上一帧水平机体系的前向米、右向米、顺时针弧度排列。全量 103,501 个光心逐项与上游 `camera_positions` 比对，最大误差为 0。光心沿水平前向平移 `cam_forward_m`，渲染保留完整姿态。
- 直接用原始位置复算 100,901 个动作时，最大右移误差为 0.091427 m。对 1,516 条 `legacy_rerender/` 示教，仅在动作审计与机体跟踪时将位置沿水平前向回退 `cam_forward_m`，得到推断的 `body_positions`。此时全量前、右、偏航误差最大值分别为 0.0001064 m、0.0001934 m、0.0001535 rad。这里的参考点解释来自实测，原始位姿、光心、动作标签均保留。训练 RGB 使用与上游一致的光心，复现旧轨迹的机体运动时需留意这项偏移。
- `load_benchmark` 保留 HabitatGS-LN 的 157 条原始任务，也能读取 Short-Horizon OVON 的 524 条标注。后者依赖 HM3D 等外部资产，此处只审计索引。仅对 HabitatGS-LN 调用 `prepare_task`。起点加一次相机高度，物体标签从 InteriorGS XY 投影到 Habitat XZ 并取凸包。训练示教终点不能替代物体轮廓。
- `NavMesh` 读取 Habitat MSET v2 单瓦片、Detour v7 平面网格，合并可行走多边形，保留洞与孤岛。网格已按 0.1 m 半径生成。扫掠覆盖相邻采样间的完整线段，包括起点。路径查询在连通区域内以可见图 A* 求平面最短路，离网或跨孤岛返回无穷。45 个官方网格均通过哈希检查，157 对起终点均可达，距离 1.978–7.114 m，平均 3.171 m。该结果检验几何和坐标，未执行导航策略。平面网格不检查悬空障碍物，路径算法也不保证与 Habitat 原生 PathFinder 的选路逐点一致。
