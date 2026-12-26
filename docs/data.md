# 从 InteriorGS 到可飞的语言导航任务

先按 [README](../README.md) 建好 Linux x86-64 的 `sim` 镜像，并准备好同一数据根目录下的 PEAR 源码 `refs/up`。场景和任务生成只用 CPU，采集 BC 示教时需要一张空闲渲染卡。以下命令均从仓库根目录执行。将数据盘和密钥文件改成自己的绝对路径。83 个运行时 PLY 共 16,781,892,618 字节，建议为场景、转换临时文件及示教至少预留 25 GB。模型、训练和回放另计。

```bash
export PEAR_ROOT=/data/aer-pear
export NAV_ROOT="$PEAR_ROOT"
export SIM=7
HF_FILE=/data/secrets/hf_token.txt
```

## 1. 取得固定版本和原始资产

在 [InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS) 取得访问权限，将有读取权限的 HF token 单独存放在上述文件中。仅下载时通过 `PEAR_HF_FILE` 只读挂载，不写入仓库。准备时 `PEAR_PREPARE=1` 允许写入场景和 ScaleNav 源码目录。

```bash
PEAR_PREPARE=1 ./pear-nav sim cpu python -m aer_pear.assets source
./pear-nav sim cpu bash docker/scene-tools.sh /nav/cache/scene-tools
PEAR_PREPARE=1 PEAR_HF_FILE="$HF_FILE" ./pear-nav sim cpu python -m aer_pear.assets fetch
./pear-nav sim cpu python -m aer_pear.assets verify
```

仅做 CPU 审计时，用 `geometry` 代替 `fetch`，跳过场景转换器安装和全量 `verify`。这个模式只取 83 份标签和 83 个网格并核对哈希，后续可按需补齐 PLY。

首次试跑可给 `fetch` 和 `verify` 同时加 `--sample`，验证 38 份新增标签与 3 个代表房间。正式执行去掉该参数，已存在文件会复核并复用。若仅缺 38 份标签，执行 `PEAR_HF_FILE="$HF_FILE" ./pear-nav sim cpu python -m aer_pear.assets labels`。文件校验失败时先检查路径和版本，移走报错文件后重跑下载。不要把不同来源的同名场景混在一起。

| 资产与版本 | 用途和保存位置 |
|---|---|
| [MachEmbodied/ScaleNav @ 40b74e2](https://github.com/MachEmbodied/ScaleNav/tree/40b74e2e83948d76623d17067d7644a46a6d08dc) | `refs/ScaleNav`。对解压后的文件名和内容做 SHA-256 汇总校验。使用原版 HabitatGS-LN 任务、转换器和评分代码。 |
| [RukawaY/gs_scenes @ 9ea47e0](https://huggingface.co/datasets/RukawaY/gs_scenes/tree/9ea47e0f108f4d57db1087ab1468f320e729e72f) | 按 [public_scenes.json](../scale_nav/public_scenes.json) 获取 38 个网格到 `data/navmeshes`。只取网格。 |
| [Yangyihui/ScaleNav-Data @ 05fc191](https://huggingface.co/datasets/Yangyihui/ScaleNav-Data/tree/05fc1914f23b2f75055917acb8d4f987b15eac75) | 45 个官方网格到 `data/interior/navmeshes`。 |
| [spatialverse/InteriorGS @ 334dfee](https://huggingface.co/datasets/spatialverse/InteriorGS/tree/334dfeea4e0241033b4e5de97c01bc7c9c080530) | 读取每室 `labels.json`。38 室存到 `refs/labels`，45 室存到 `data/interior/labels`。取 77 个 `3dgs_compressed.ply` 逐一转换。 |
| [RukawaY/gs_scenes @ ea64538](https://huggingface.co/datasets/RukawaY/gs_scenes/tree/ea6453855938dd3d4395c4c449fedefb7e6603b7) | 另 6 个官方场景有已发布的运行时 PLY，直接取用。 |

[下载器](../aer_pear/assets.py) 将所有飞行用 PLY 存到 `data/interior/scenes`。使用 Node 22.17.0、splat-transform 3.10.1、playcanvas 2.24.4。38 室按 ScaleNav 模拟坐标绕 X 轴转 90°，39 室调用原版 `scripts/prepare_gs_assets.py` 中的转换器。转换成功后释放临时压缩文件。

`verify` 可离线执行，逐文件复算 **83 个网格、83 份标签、83 个运行时 PLY** 的 SHA-256。官方 45 室期望值来自固定版本的 HabitatGS-LN 清单，另 38 室的网格哈希来自公开清单，标签和转换产物哈希固定在下载器内。本次对 83 室执行全量验收，另从源头重取了直供、旋转和官方转换三类样本各一室。

## 2. 从网格和标注重建任务

```bash
./pear-nav sim cpu python -m aer_pear.tasks --workers 8
```

输出 `runs/tasks.json` 共 **4,376 条**，默认参数的 SHA-256 为 `67d4cadf8d132dfa1ee5c6b41901d72c59453000add7d7a84995e99df2d04225`。本次 6 与 8 个进程重建结果逐字节一致。任务文件含评分真值，只能由环境、教师和评测程序使用。在线策略只接收指令、RGB 和机载观测。

| 用途 | 房间 | 任务 | 独立位置 | 原始目标标签数 | 同起点指令对（无左右提示） | 初始直飞可达 | 目标线受阻 | 沿目标线无法提前停靠 | 再排除初始直飞可达 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 30 | 3,207 | 2,843 | 52 | 364（219） | 702 | 1,057 | 917 | 867 |
| val | 4 | 512 | 433 | 26 | 79（48） | 100 | 193 | 164 | 155 |
| novel | 4 | 500 | 419 | 25 | 81（62） | 100 | 172 | 142 | 130 |
| test | 45 | 157 | 147 | 86 | 0 | 91 | 34 | 29 | 21 |

[任务生成器](../aer_pear/tasks.py) 只用静态标注和可通行网格构造前 4,219 条，训练、验证、留出比例为 **76.0% / 12.1% / 11.9%**。每个场景 ID 只属于一个集合，训练为 38 室扣除下列 8 室。独立位置按场景 ID 和起点 XYZ 去重。

- **val** 用 `0047_839892`、`0113_839991`、`0191_840178`、`0039_839888`。第一间是原公开清单保留的验证室。训练中的小验证集依照任务 ID 固定排序，按房间轮流选取。
- **novel** 用 `0034_839886`、`0121_840013`、`0206_840163`、`0405_840145`。用于观察同一生成规则能否迁移到留出房间。
- **test** 保留另外 45 室全部官方原始字段和顺序，仅追加索引与难度诊断。包括 124 条 object、30 条 near 和 3 条 doorway。该集合不受合成任务的距离、视野和配对筛选限制。

### 起点、可见性与指令

每室用 `SHA256("pear-v1/" + scene_id)` 前 8 字节的小端整数作随机种子，在内缩 0.30 m 的网格上取候选点。每室最多 128 条，优先取至多 32 对，再取至多 25 条直飞和其余需转向的单目标任务，条件不满足就少取。实际训练室每室 31 至 128 条。训练集到导航点的最短路落在 2–3、3–4、4–5、5–6 m 的任务分别为 855、799、806、747 条。

目标取常见物体的唯一实例框。初始相机水平视场 88°，离地 0.352846 m，前移 0.35 m。要求目标框在 512×288 投影至少宽 12 像素、高 9 像素，框内选三个高度，至少一条视线通过其他标注框的遮挡检查。这只能近似判断可见性，未标注遮挡、重建缺损及同类歧义仍可能影响识别。英文模板仅在同类物体可用方向消歧时加入左右提示。

配对任务共享场景、初始位姿与相机，两目标名称不同且成功区域互斥，沿初始朝向均无法直接完成。例如 `0034_839886-pear-0000` 和 `0001` 共用同一画面，指令分别是 “Fly to the television and stop nearby.” 和 “Fly to the armchair and stop nearby.”。应单列**同对均成功**及**无左右提示的同对均成功**，用来检查策略是否根据指令改变目标。

### 难度和局限

- `straight` 检查沿初始朝向到首次离开网格前是否存在满足停车条件的位置。三条门口任务用 100 点采样近似。实际控制器还会受惯性、测距、动作块和时限影响。
- `blocked` 检查起点到导航点的线段是否穿出可通行区。`strict` 进一步要求该方向上首次受阻前始终离物体轮廓超过 1.681 m，排除提前停靠。门口任务不计入 `strict`。初始航向可能不同于目标线，最后一列才同时满足 `strict and not straight`。其他方向仍可能直达。
- 物体及附近任务按 [ScaleNav 评分胶囊](method.md#机心距离和基准距离为何不同)到目标轮廓距离 ≤ 1.25 m 评分，门口按到导航点的网格距离 < 1.25 m 评分。能到达与能主动停车要分开报告。网格测距与碰撞共享平面几何，无法证明实机避障安全性。
- 房间互斥只约束本实验训练、验证和评测。旧分支已使用官方测试集，基础模型预训练语料也未经此处审计。应分别报告各集合及实际评测子集，避免把模板语言短程导航推广到长程记忆或任意指令。

## 3. 为同主干 BC 单独采集示教

在线 PEAR 的训练候选来自 `train`，无需读取 BC 示教。若启用短距离课程，`geodesic_m < 3.8 and not strict` 给出 1,240 条候选。实际抽样和有效更新依赖训练配置与回报分布。BC 单独走下列步骤，将 `SIM` 设为一张空闲渲染卡。采集与审计均使用 Docker。

```bash
./pear-nav sim "$SIM" python -m aer_pear.teacher --per-room 20
./pear-nav sim cpu python -m pytest -q -p no:cacheprovider tests/test_pear_tasks.py
```

[教师](../aer_pear/teacher.py) 只读训练集，按 `SHA256("bc-v1/" + id)` 排序，每室先选最多 4 对，补到 4 条直飞、5 条 `strict and not straight`，再优先用需转向的任务补到 20 条。教师用目标真值、位姿与网格最短路在 1.26 m 处取前瞻点，结合各候选方向净空选动作。执行和策略共用 `FlightEnv.step`、前向刹停、Crazyflow 旋翼动力学、100 拍上限和 10 轮上限。动作 0 主动停止，1–7 转向后前进，8–9 原地转向。

`runs/expert-summary.json` 记录任务文件哈希、全部尝试、终止原因及逐室覆盖，采集中断可重跑原命令续采。只有成功轨迹进入 `runs/expert/<id>.json`。每条保存 `id`、`actions` 和等长的 `observations`。每轮观察是执行该动作前的 JPEG（Base64）、指令及状态，含上次动作、相对里程计和前右后左净空。最后一帧对应 STOP。BC 训练按决策样本抽取，较长轨迹贡献更多样本。

参考采集共 600 次，成功 **579** 次，覆盖全部 30 室，每室 17–20 次成功。14 次达到 100 拍，7 次达到 10 轮。成功集有 2,764 个决策样本，其中 579 个 STOP、82 对完整配对轨迹。直飞成功 119/120，受阻 218/238，严格受阻 191/211。这是使用真值的教师覆盖率，不能当作 BC 的导航成绩。

完整复现后应看到 **6 项测试通过**。它们检查下载授权与哈希、房间划分、薄障碍、框投影、全部任务的相机和路径、官方字段保留、配对条件以及成功示教的图像、状态和动作对齐。尚未准备任务或采集示教时，对应检查会显示跳过。

## 4. 核对房间、指令和示教帧是否重复

**房间隔离能证明到哪一步？** 对任务清单实际使用的 83 个场景，网格文件有 83 个不同的 SHA-256，标注文件也有 83 个。两套评测的 657 条任务共用 575 幅不同首帧。将 BC 成功示教的全部 2,764 个 JPEG 与这些首帧按原始 JPEG 字节求交，交集为 0。这里只查完全相同的文件，无法排除近似视角、相似户型或基座预训练数据的重叠。

**语言隔离单独检查。** 用 3,207 条训练候选中所有 `instruction` 和 `target_label` 的原始字符串建立两个集合。逐条判断是否有完全相同的字符串。实际参与梯度更新的指令只占候选集的一部分，所以表中「有」表示候选中存在，不能据此判断模型一定用过这条文本。下表是原始策略的成功条数。

| 集合 | 核对字段 | 在候选中 | 任务数 | PEAR | BC | 原始 Qwen |
|---|---|---|---:|---:|---:|---:|
| novel | 完整指令 | 有 | 492 | 173 | 158 | 165 |
| novel | 完整指令 | 无 | 8 | 3 | 3 | 0 |
| test | 完整指令 | 无 | 157 | 90 | 80 | 92 |
| novel | 目标标签 | 有 | 494 | 173 | 158 | 165 |
| novel | 目标标签 | 无 | 6 | 3 | 3 | 0 |
| test | 目标标签 | 有 | 61 | 36 | 31 | 36 |
| test | 目标标签 | 无 | 96 | 54 | 49 | 56 |

两个字段对相同任务分别分组。标签依据原始名称，可能有别名、拼写或语言差异。官方测试还改变了相机视场和任务分布，因此不能把这 96 条解释成严格的零样本新物体识别。留出房间主要检验模板指令迁移到新场景。两者都没有验证多轮记忆和任意长指令。

按 README 第 4 节任选一路，保留该路线的 `RUN`，再运行下列命令。每行依次输出集合、字段、是否有重复、任务数和三种模型的成功数。最后一项只在本地完成示教采集后输出，依次为示教帧数、评测不同首帧数和交集大小。

```bash
./pear-nav sim cpu python - "$RUN" <<'PY'
import base64, hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
tasks = json.loads(Path("/nav/runs/tasks.json").read_bytes())
scenes = {t["scene_id"] for t in tasks}
official = {t["scene_id"] for t in tasks if t["split"] == "test"}
for suffix, regular, benchmark in [
    ("navmesh", "data/navmeshes", "data/interior/navmeshes"),
    ("json", "refs/labels", "data/interior/labels"),
]:
    files = [Path("/nav", benchmark if k in official else regular, k + "." + suffix)
             for k in scenes]
    hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert len(hashes) == len(scenes) == 83

def read(tag, key):
    return json.loads((root / tag / (key + ".json")).read_bytes())

images = set()
for split in ("novel", "test"):
    panel = [r for r in tasks if r["split"] == split]
    images.update(read("eval-pear", r["id"])["initial_sha256"] for r in panel)
    for field in ("target_label", "instruction"):
        candidates = {r[field] for r in tasks if r["split"] == "train"}
        for shared in (True, False):
            ids = [r["id"] for r in panel if (r[field] in candidates) == shared]
            hits = [sum(read(m, k)["flight"]["metrics"]["success"] for k in ids)
                    for m in ("eval-pear", "eval-bc", "eval-bc-base")]
            print(split, field, shared, len(ids), hits)
expert = Path("/nav/runs/expert")
if expert.is_dir():
    samples = [hashlib.sha256(base64.b64decode(obs["image"])).hexdigest()
               for p in expert.glob("*.json")
               for obs in json.loads(p.read_bytes())["observations"]]
    print(len(samples), len(images), len(set(samples) & images))
PY
```

## 数据来源与引用

场景来自 SpatialVerse Research Team、Manycore Tech Inc. 的 [InteriorGS](https://github.com/manycore-research/InteriorGS)。研究和教学使用请先查看 [InteriorGS 条款](https://kloudsim-usa-cos.kujiale.com/InteriorGS/InteriorGS_Terms_of_Use.pdf)。官方测试指令与任务定义来自 [ScaleNav Authors](https://github.com/MachEmbodied/ScaleNav)，其[标注许可](https://github.com/MachEmbodied/ScaleNav/blob/40b74e2e83948d76623d17067d7644a46a6d08dc/annotations/LICENSE)和[第三方来源](https://github.com/MachEmbodied/ScaleNav/blob/40b74e2e83948d76623d17067d7644a46a6d08dc/THIRD_PARTY_NOTICES.md)单独适用。本文展示策略比较的实验图和仪表回放。仓库不分发原始图像集、场景、标注文件、示教图像或网格，任务清单在本地重建。
