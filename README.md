# CrazyMARL · Crazyflie 协作吊载

两架 33.5 g 的 Crazyflie 通过缆绳共同稳定一枚载荷。先从随机位置恢复定点，再跟踪八字、增加载荷或加入观测噪声。本分支还覆盖单机空载、单机吊载和三机吊载，分别比较直接迁移双机策略与重新训练的效果。

[离线双机对比页](docs/media/replay.html) · [全部测试结果](docs/results.md) · [从 Docker 开始复现](docs/docker.md) · [算法、动力学与指标](docs/method.md)

![两机在扰动中协同跟踪八字](docs/media/figure.gif)

预览按约 2.5 倍速播放。下载 [MP4](docs/media/figure.mp4) 可按正常速度播放，下载 [HTML](docs/media/replay.html) 后用浏览器打开，可同步拖动两种策略的时间线，切换任务、起点和控制器，也能核对全量测试中的每个起点及失败原因。

## 先运行一次

切换到 `official-crazymarl` 分支，或[下载分支 ZIP](https://github.com/superboySB/crazyflow/archive/refs/heads/official-crazymarl.zip) 解压。在项目根目录执行以下命令。只需要宿主 Bash 与 Docker，无需安装本地 Python、MuJoCo、训练依赖或显示服务。

```bash
chmod +x marl gpu-entrypoint
./marl setup
./marl test
./marl original --config recovery --num-quads 2 flights.episode_length=500 flights.num_envs=1
./marl plots
```

`./marl original` 用本分支训练的 TFLite 模型运行原版 `fly.py`，生成 2 秒短片和批量 ASDF 记录，见 `outputs/upstream/experiments_data/`。`plots` 用发布的逐局数据生成 `outputs/analysis/` 下的图表和表格。

本分支沿用 [IMRCLab/CrazyMARL](https://github.com/IMRCLab/CrazyMARL/tree/fca7b6e05f3b5e816be7c982c91d69eb92925f91) 的原生 JaxMARL、Brax/MJX、Crazyflie、缆绳与电机动力学，借鉴 Crazyflow 分支的 JAX 批量实验组织方式。上游固定提交只展示预训练策略的效果，未提交示例路径所指的 TFLite 文件。**这里发布的模型全部由本分支训练**，作者模型如另行获得，可用 `--model-path outputs/文件名.tflite` 载入。保留原生 MuJoCo 相机与原始推理脚本，另提供数据仪表回放。结果仅覆盖仿真。

**跨分支参数辨识教程**　需要测量机体质量、惯量、转速与推力关系时，请使用 [Crazyflow 的 cf21B_500 辨识手册](https://github.com/superboySB/crazyflow/blob/501f76dee47ab8256aae6e9238802f994d10c8dc/docs/identification.md)。在独立目录打开[对应版本](https://github.com/superboySB/crazyflow/tree/501f76dee47ab8256aae6e9238802f994d10c8dc)，按其中的 `./dani setup` 开始，无硬件可先跑第 6 节的合成数据。该流程面向 Crazyflow 的机体和控制参数。本分支保留 CrazyMARL 原版的 33.5 g 机体、转速代理滤波和随机推力上限，`./marl` 不读取辨识生成的 TOML。本文的增益搜索只调整控制策略，未替换物理参数。

## 双机结果

主训练使用 8,192 个并行世界，每次更新采集 128 步，共 1,000 次更新，种子 11、29、47 各 10.49 亿环境步。随后冻结策略，对几何反馈增益和网络修正尺度做交叉熵搜索，每种子另用 9,216 万步。固定 512 个独立验证起点选择权重。双机测试使用另一随机键，每场景 512 个配对起点、9 个控制器，共 18,432 局。

按统一的增益输入路径重测，三份未调参模型在验证集上的达标率为 73.4%、75.0%、74.0%，调参后三份模型为 82.0%、80.9%、81.6%。发布的 [actor.tflite](release/actor.tflite) 来自 **种子 47、第 850 轮 PPO 和第 11 轮增益搜索**。它的验证存活率为 92.4%，在兼顾存活、精度和全程误差的综合分上最高。模型在正式测试前已锁定。

定点达标要求全程无提前终止且最后 1 秒平均误差低于 20 cm。八字达标要求全程无提前终止且从第 2 秒起位置均方根误差低于 35 cm。正式测试的绳长由训练时的 35 cm 增至 45 cm。噪声和重载录制 10 秒，定点与八字为 20 秒。

各场景达标数和达标率如下。每格分母为 512，严格条件和失败原因另列在 [完整统计](docs/results.md)。

|训练方案 · 种子|定点恢复|八字跟踪|20 g 重载|观测噪声|
|---|---:|---:|---:|---:|
|几何反馈|194（37.9%）|2（0.4%）|125（24.4%）|192（37.5%）|
|IPPO · 11|354（69.1%）|386（75.4%）|212（41.4%）|376（73.4%）|
|残差 4,096 · 11|355（69.3%）|422（82.4%）|204（39.8%）|367（71.7%）|
|残差 8,192 · 11|374（73.0%）|431（84.2%）|206（40.2%）|381（74.4%）|
|残差 8,192 · 29|361（70.5%）|430（84.0%）|202（39.5%）|370（72.3%）|
|残差 8,192 · 47|372（72.7%）|426（83.2%）|205（40.0%）|368（71.9%）|
|调参后 · 11|399（77.9%）|415（81.1%）|241（47.1%）|402（78.5%）|
|调参后 · 29|407（79.5%）|446（87.1%）|242（47.3%）|411（80.3%）|
|**主发布 · 47**|409（79.9%）|390（76.2%）|250（48.8%）|409（79.9%）|

**重载场景的失败率最高。** 主模型在 512 局中完成 250 局，181 局触地、37 局机间过近、8 局低于载荷，另有 36 局存活但误差过大。按双机中较弱一架的静态推重比分组，低于 1.20 时达标 150/383（39.2%），其余为 100/129（77.5%）。这项诊断忽略绳角和力矩约束，只表示相关性。

八字任务中调参种子 29 完成 446 局，高于主模型的 390 局。三份调参模型在八字任务中都没有一局达到严格的 10 cm 均方根误差要求。IPPO 在定点恢复中达标率较低，但其存活局的末秒平均误差为 5.8 cm，比主模型的 9.9 cm 更小。选择模型时需同时看失败率和存活局精度。

![验证曲线、冻结增益搜索、独立测试与并行吞吐](docs/results.png)

[逐局分析](docs/results.md)列出所有种子、严格 10 cm 达标率、存活率、条件误差、失败处罚误差、首个失败原因、同起点分歧、推力余量与吞吐。基准 IPPO 使用原奖励和局部价值函数，残差 PPO 引入几何反馈、奖励塑形与集中价值函数。IPPO 和 4,096 环境对照各训练一次，与主训练单个种子使用相同数量的环境步。两套算法优化次数不同，这组对比不能隔离单一结构的因果作用。

**并行度与耗时。** 同种子采集相同的 10.49 亿环境步，8,192 环境耗时 485.9 秒，4,096 环境连续采两个片段耗时 581.0 秒。两者均含训练循环内编译与验证。另测仅含策略和物理的吞吐，512、8,192、16,384、32,768 环境分别约 56.5 万、401 万、449 万、454 万步/秒。增至 16,384 环境后继续加倍，吞吐改善有限。

## 原版复核

`./marl parity` 将精简的跨步状态与原始环境逐步核对。双机 128 步固定动作下，单步位形最大绝对差约 `1.86e-9`，奖励和终止差为零。[原始录像](docs/media/original.mp4) 是种子 11 未调参策略在官方 `fly.py` 中的 8 秒输出，其他仪表视频取自正式测试的实际位形。

`./marl reference` 使用原 TFLite 批量推理和官方泛化脚本的默认配置。这里的绳长为 30 cm、载荷 10 g，种子 0，共 1,000 局，每局 10 秒。官方统计将首次终止索引与批量大小比较，约在 4 秒后终止也可计入。以下将原式和完整时域口径分列。

|双机模型|上游统计条件|无提前终止|完整且末秒误差 < 20 cm|
|---|---:|---:|---:|
|IPPO 对照 · 种子 11|443|218|210|
|4,096 环境 · 种子 11|738|717|712|
|未调参 · 残差种子 11|739|707|700|
|未调参 · 残差种子 29|731|708|699|
|未调参 · 残差种子 47|730|707|702|
|调参种子 11|815|791|782|
|调参种子 29|819|805|795|
|主发布 · 调参种子 47|821|808|801|

三个种子的完整达标率均有提高，平均从 70.0% 提升至 79.3%。以种子 47 为例，使用同一套网络、同一批初态复核。按完整飞行且末秒误差低于 20 cm 计，669 局双方都达标，132 局仅调参后达标，33 局仅调参前达标，166 局都未达标，净增 99 局。调参在部分起点上也会失去原本能完成的任务。另两份模型的配对统计见[完整结果](docs/results.md)。

上游仓库内 CSV 对种子 0 记录的原式值为 80.50%。本分支按等采样预算训练的 IPPO 在这项配置上明显较弱。原仓库双机训练配置约 20 亿步，这里的对照为 10.49 亿步，重置调度和实现也有差异。缺少作者模型，无法逐局复核 CSV 或单独判断差距来自哪一项。

**训练时的绳长有多重要？** 看到 IPPO 的差距后，固定种子 11 的策略文件和同一原版评测脚本，只把绳长从 30 cm 调回训练时的 35 cm。IPPO 的完整达标率从 21.0% 升至 60.8%，未调参残差从 70.0% 升至 73.1%，调参残差从 78.2% 升至 82.0%。原始起点采样也依赖绳长，因此这是整体配置变化下的敏感性检查。[逐局数据](release/cable35/)没有用于挑选模型。

## 更改机数后，双机策略能否直接使用？

使用双机未调参种子 11 的同一个网络，按机数聚合邻机相对位置，与各构型从头训练比较。专训均用 4,096 环境、600 次更新、种子 11。表内每格为同一批 256 个起点中的达标局数。

|任务|几何反馈|双机直接迁移|按构型专训|
|---|---:|---:|---:|
|单机空载恢复|140|21|241|
|单机吊载恢复|90|146|166|
|单机吊载八字|0|149|163|
|三机吊载恢复|36|104|118|
|三机吊载八字|0|127|152|

双机策略迁移到空载时，252 局完整飞完，只有 21 局达到精度要求。换成空载专训模型后达标率为 94.1%。三机定点任务中，专训模型将达标数从 104 提高至 118，但要求末秒误差低于 10 cm 时，达标数从 93 降到 4。三机训练绳长为 40 cm，原版测试为 30 cm，机间过近是专训模型的首要失败原因（83 局）。迁移与专训均只测一个训练种子。

## 视频

仪表视频在正式测试保留的前 16 局中按索引取首个达标案例。双机四组均为第 1 局，重载失败为第 4 局（约 1.70 秒触地）。画面包含官方模型的跟拍、俯视轨迹、当前电机指令均值和载荷位置误差。

[原版相机](docs/media/original.mp4) · [定点恢复](docs/media/recovery.mp4) · [八字跟踪](docs/media/figure.mp4) · [加重载荷](docs/media/heavy.mp4) · [观测噪声](docs/media/noisy.mp4) · [提前终止](docs/media/failure.mp4)

[单机空载](docs/media/free.mp4) · [单机吊载](docs/media/single.mp4) · [三机吊载](docs/media/trio.mp4)

## 从头训练

![仿真、策略、训练与部署](docs/media/architecture.svg)

全部训练和增益搜索共使用 6,305,792,000 个环境步，不含验证、评测和吞吐测试。以下示例假定第 0 号 GPU 已能通过 Docker 访问。先按上文构建 CPU 镜像，再构建 GPU 镜像。每个命令都将计算和文件生成放在容器里。长训前建议先按[完整手册](docs/docker.md)的小批示例检查机器。

```bash
export CF_DEVICE=gpu CF_GPUS=device=0
./marl setup
./marl campaign outputs/runs
./marl compare outputs/runs outputs/runs/test
./marl scale --model outputs/runs/residual/11/best.npz --out outputs/runs/scale.json
./marl fleet outputs/runs
./marl transfer outputs/runs outputs/runs
./marl plots --root outputs/runs
./marl viewer --scores outputs/runs/test --out outputs/replay.html
./marl export --winner outputs/runs --out outputs/actor.tflite
./marl reference --model outputs/actor.tflite
```

只评测已有模型时，运行 `./marl compare` 和 `./marl transfer` 即可。查看已发布的训练曲线用 `./marl tensorboard`，查看自己的训练用 `./marl tensorboard outputs/runs`。浏览器访问 [127.0.0.1:6006](http://127.0.0.1:6006)。

| 内容 | 存放位置 |
|---|---|
| 双机预训练推理 | [验证选优策略](release/actor.tflite)、[固定种子 11](release/anchor.tflite)、[导出误差](release/actor.json) |
| 不同机型预训练推理 | [单机空载](release/free.tflite)、[单机带载](release/single.tflite)、[三机带载](release/trio.tflite) |
| 带 TensorBoard 的最佳策略与配置 | [双机长训](release/residual/)、[增益搜索](release/tuned/)、[IPPO](release/ippo/)、[并行度对照](release/compact/)、[单机](release/single/)、[空载](release/free/)、[三机](release/trio/) |
| 独立评测 | [双机逐局](release/test/)、[单机吊载](release/test-single/)、[三机吊载](release/test-trio/)、[单机空载](release/test-free/)、[吞吐原始计时](release/scale.json) |
| 原始环境复核 | [双机核对](release/parity.json)、[TFLite 原版统计](release/official/) |

[上游文件校验值](lock/official.sha256) · [CrazyMARL Apache 2.0 许可](docs/CRAZYMARL-LICENSE) · [原仓库 MIT 许可](LICENSE)
