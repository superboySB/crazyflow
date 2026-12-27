# 用同一时钟比较八字轨迹

[下载离线回放页](../release/videos/replay.html) · [查看视频目录](../release/videos/) · [下载原始仿真记录](../release/traces.npz)

前八段影片展示同一工况下三次独立仿真。青色对应官方 RAPTOR，紫色对应 CTBR，绿色对应 JAX BPTT。三架 Crazyflie 各自跟踪同一参考轨迹，相互之间没有作用力。每个工况只展示文件中保存的配对记录。关于整体成功率和跨起点鲁棒性，请使用[项目首页](../README.md)的批量评测数据。

## 八个配对场景

点击场景名查看 MP4。表中 Hz 表示 RAPTOR 和学习策略的调用频率，以及 CTBR 外环的请求频率。CTBR 角速度内环固定 500 Hz。每条记录从同一高度开始，水平八字的 X、Y 半幅分别为 1 m、0.5 m，单圈 6 秒。

|场景|调用频率|改动|
|---|---:|---|
|[标称](../release/videos/nominal.mp4)|100 Hz|基准条件|
|[低频](../release/videos/slow.mp4)|50 Hz|每 20 ms 更新一次|
|[高频](../release/videos/fast.mp4)|500 Hz|每 2 ms 求值，主隐状态保持 100 Hz 提交|
|[状态延迟](../release/videos/sense.mp4)|100 Hz|反馈状态整体延迟 10 ms|
|[指令延迟](../release/videos/actuation.mp4)|100 Hz|目标转速延迟 10 ms 进入电机|
|[电机响应](../release/videos/inertia.mp4)|100 Hz|升速系数乘 0.65，降速系数乘 0.80|
|[负载与阵风](../release/videos/gust.mp4)|100 Hz|质量提高 6%，加入时变风扰动|
|[复合扰动](../release/videos/compound.mp4)|200 Hz|质量提高 4%，叠加风、电机响应变化、线速度延迟 20 ms 和指令延迟 5 ms|

具体参数见[工况定义](../raptor/cases.py)。「状态延迟」同时推迟位置、姿态、线速度、角速度。复合工况的反馈端仅推迟线速度，且另有多项扰动，无法单独归因。

**为什么要同时看电机命令？** 在这组配对飞行中，主模型从 50 Hz 切到 500 Hz 后，三维 RMSE 从 7.18 cm 降至 3.65 cm，四路平均指令总变差却从每秒 6.67 上升到每秒 10.89。100 Hz 的这两项读数分别为 0.36 cm 和每秒 0.072。仅凭位置轨迹，很容易漏掉频繁的电机命令调整。可在离线页选择「指令 TV」对照三段曲线。

## 第九段 · PX4 SITL 闭环

[观看 PX4 SITL 对照](../release/videos/sitl.mp4) · [官方固件记录](../release/sitl/official/trace.npz) · [自训固件记录](../release/sitl/trained/trace.npz) · [重新编译并运行固件](firmware.md)

左右栏分别取 PX4 的 `mc_raptor` 加载官方和自训权重时，实际通过 uORB 闭环产生的两份轨迹。中栏为上一节标称工况的 CTBR，运行于 JAX。三栏均用 100 Hz 外环、2 kHz Crazyflow 物理和同一条参考轨迹。离线对照页展示批量评测文件中的策略，固件对照单独保存在这段 MP4 中。

生成前校验两份 `test.json` 中的轨迹摘要、工况、完成标志、三维误差与指令总变差，检查 uORB 时间戳单调递增，逐条验证 `2 × actuator_motors[[0,3,1,2]] − 1` 与飞行时记录的动作完全相同。再用 [plant.rpm](../raptor/plant.py) 还原每条动作对应的转速指令。固件每 10 ms 更新一次，期间保持指令，因此只需按 100 Hz 回读计算指令总变差。姿态和机械转速直接读取飞行记录。回放按仿真时间同步，保留每条记录自己的参考值。uORB 的墙钟间隔不用于播放速度。

在这两次固件闭环中，官方与自训模型的三维 RMSE 分别为 15.29 cm 和 0.36 cm，高度 RMSE 分别为 1.88 cm 和 0.04 cm。自训模型的平均指令总变差则从官方模型的每秒 0.0351 增至每秒 0.0718。这些数据仅对应标称条件下的仿真飞行。

## 第十段 · 50 Hz 训练对照

[观看 50 Hz 对照](../release/videos/slow-training.mp4)。本段使用低频工况的同一组记录，将三栏换成官方 RAPTOR、主模型 JAX BPTT 和混合时钟训练的 Rate BPTT。重点比较外环每 20 ms 才调用一次时，能否完成两圈、垂直偏差有多大以及电机命令是否平滑。

三种策略都完成两圈。主模型与 Rate BPTT 的三维 RMSE 分别为 7.18 cm 和 0.79 cm，高度 RMSE 分别为 0.61 cm 和 0.10 cm。四路平均指令总变差由每秒 6.6704 降至每秒 0.0510。官方 RAPTOR 在同一工况下平均每秒 0.0340，三维 RMSE 为 15.47 cm。

## 第十一段 · 更快的三圈八字

[观看提前终止的对照](../release/videos/rapid.mp4) · [三圈原始记录](../release/rapid/traces.npz) · [逐策略统计](../release/rapid/metrics.csv)

控制频率保持 100 Hz，将 X、Y 半幅增至 1.28 m 和 0.64 m，单圈从 6 秒缩短至 4 秒。三栏分别为官方 RAPTOR、主模型 JAX BPTT 和延迟训练的 Lag BPTT。这是单独的快速轨迹测试，前八段的离线对照表不包含这一行。

|策略|2 kHz 物理时钟的终止时间，从仿真开始算|影片 STOP，从计分开始算|完整三维 RMSE|
|---|---:|---:|---:|
|RAPTOR|8.913 s|+2.92 s|未完成|
|JAX BPTT|6.288 s|+0.29 s|未完成|
|Lag BPTT|完成三圈|无|14.74 cm|

前两列特写在最后的有效记录处定格，底栏撤下整段分数。影片按 100 Hz 记录标出首个缺失采样，因此 STOP 等于表格中 `first_missing_sample_s` 减去 6 秒，与物理时钟的 `first_failure_s` 最多相差一个采样周期。要逐帧复核，可按下文命令生成单独的快速轨迹交互页。

## 第十二段 · 500 Hz 训练对照

[观看 500 Hz 对照](../release/videos/high-training.mp4)。三栏分别为官方 RAPTOR、主模型 JAX BPTT 和高频训练的 HF BPTT。三者每 2 ms 求值，主隐状态每 10 ms 提交一次。对照飞行器当前位置、轨迹误差和指令总变差，可看出更改训练方式后对高频调用的适应情况。

|500 Hz 配对记录|三维 RMSE|高度 RMSE|四路平均指令 TV，每秒|
|---|---:|---:|---:|
|RAPTOR|15.25 cm|1.87 cm|0.1462|
|JAX BPTT|3.65 cm|0.25 cm|10.8922|
|HF BPTT|0.48 cm|0.07 cm|0.1807|

表格和影片取自 Crazyflow 的 JAX 批量评测。[主模型固件](../release/sitl/trained/test500.json)与[高频模型固件](../release/sitl/hf/test500.json)另外进行了 500 Hz 闭环验证。两份固件报告中的平均指令总变差为每秒 10.7412 和 0.1807，均按各自 uORB 回读统计。

## 从总误差追到具体时刻

1. 将 [replay.html](../release/videos/replay.html) 下载到本地并用浏览器打开。页面内嵌八个工况、九种控制器的记录，可断网使用。先在下方「工况对照」表比较三维 RMSE，再切换至高度 RMSE 和高度误差峰峰值。选中「与首行做差」后，同一列显示各工况相对首行的变化。
2. 点按行首进入感兴趣的工况，点按任一策略卡片中的「定位最大高度偏差」。三种策略同步停在那一帧。右图可切换至指令 TV、倾角或平均机械转速。左图切换到「相对目标 · XY」后，原点表示目标位置，可单独比较水平偏差。
3. 点击曲线定位时间，左右键逐帧移动，按住 Shift 时一次移动十帧。可将播放速度调到 0.1 倍。勾选「含预热」后拖到负时间，可复核悬停和起步。切换工况保留相对时间。卡片标题下拉框可更换或交换策略。下方勾选「只看当前三列」会按屏幕上的顺序筛选表格。
4. 切回 MP4，查看同一时刻的机体姿态与电机指令。相机跟随位置，方位和俯角固定。三栏的俯视图比例一致，高度误差图也共用纵轴。跨视频比较时请核对纵轴和比例尺。

## 读懂画面

橙线和橙点是参考路径和当前目标。彩色线只画到当前采样，机体后方显示约 0.4 秒轨迹。特写使用 Crazyflow 自带的 [CF21B_500 网格](../assets/drones/cf21B_500.xml)，将记录的位置和姿态写入 MuJoCo 后离屏渲染，不重新积分或修改控制输入。世界坐标的 Z 轴朝上，机体系为前、左、上。TILT 是机体上轴与世界上轴的夹角。

电机次序为右前 FR、右后 RR、左后 RL、左前 FL。彩条和数字是机械 RPM，白色短线是同一采样的目标 RPM。桨叶用带旋向的机械转速进行梯形积分，初相取模型默认角，半透明桨盘辅助辨认旋转平面。高速叶片在 25 帧每秒下可能出现频闪或看似倒转，判断转速请读数值。

标题旁的 3D 是当前三维位置误差范数。Z 是实际高度减参考高度，正值表示偏高。底栏为从计分起点累计到该帧的统计量。设位置误差为每帧的三维向量 `e`，单位为 m。

|栏位|计算方法|
|---|---|
|3D RMSE|`100 × sqrt(mean(ex² + ey² + ez²))`，单位为 cm|
|Z RMSE|`100 × sqrt(mean(ez²))`，单位为 cm|
|CMD TV|每个 2 kHz 物理步累加转速指令绝对变化，除以可用转速范围、计分时长后取四路平均，单位为每秒|

指令 TV 用于度量电机命令的总变差。每个物理步的指令取限幅后、指令延迟队列入口处的 RPM，归一化分母为转速上限减下限。每 10 ms 的记录包括该窗口开始时的飞行状态，以及截至该窗口末的累计指令变化。首个窗口包含计分开始与前一物理步之间的变化。浏览器卡片和曲线展示当前 10 ms 内的 TV 变化率，影片底栏和页面工况表展示累计平均值。最后一帧应与批量表格中 `tv1_s` 至 `tv4_s` 的平均值吻合。若仅对 100 Hz 的记录做差，可能漏掉角速度内环在相邻帧之间发出的指令。

计分从第 6 秒开始。每 10 ms 一条记录，6.00 至 17.99 秒共 1,200 条。预热包括 3 秒悬停和 3 秒平滑过渡。MP4 默认展示 12 秒计分段，1920 × 1080、25 帧每秒，每四条记录取最后一条显示。第一条计分画面的 0.03 秒对应原记录 6.03 秒，最后的 11.99 秒对应 17.99 秒。若影片中的任一策略在计分开始前已终止，影片自动包含 6 秒预热以保留失效过程。三栏指标均取完整采样率，浏览器保留每一条记录。GIF 每四帧选一帧，以两倍速度播放。

提前终止时，影片将最后一条有效位姿定格、压暗，并显示红色 TERMINATED。STOP 的秒数从计分起点算起，负值表示预热期间。标记对应第一条持续无效的 100 Hz 记录，实际终止可能发生在它与前一采样时刻之间。红点是此前最后的有效采样位置。终止后不再计算分数，离线表格直接显示终止时刻。若采样短暂中断又恢复，曲线在缺口处断开，特写显示 NO VALID SAMPLE，误差只计有效部分，整段指令 TV 留空。

## 从记录重新生成

在本分支根目录运行，下列命令只需要 CPU Docker，无需图形桌面。已完成项目的 CPU 镜像构建时可跳过第一条。

```bash
CF_DEVICE=cpu ./dani setup
./dani movie
CF_DEVICE=cpu ./dani python -m raptor.media.sitl --input release --out outputs/videos/sitl.mp4
./dani movie --rate-only
./dani movie --html-only --out outputs/interactive
./dani movie --cases nominal --methods 0 1 2 --video-only --no-gif --out outputs/clip
./dani test tests/test_raptor_media.py
```

默认输入 [release/traces.npz](../release/traces.npz)，默认输出 `outputs/videos/`。可通过 `--input outputs/自选目录/traces.npz` 指定新记录。影片按记录文件中工况的原顺序生成，`--cases` 接受工况标识，`--methods` 接受从零起算的三个不同策略索引。GIF 取所选视频中的第一段。HTML 总是包含文件里的全部工况与策略。第十段用独立选项 `--rate-only` 生成，按名称提取三种策略。

第九段的生成命令读取 `release/sitl/{official,trained}/` 下的 `trace.npz` 和 `test.json` 及 `release/traces.npz` 的标称 CTBR 历史。有新编译生成的两份固件记录时，在该命令末尾加 `--firmware outputs/px4` 即可使用这两份记录。

第十一段可直接用发布记录渲染，也可以先重跑快速轨迹再生成本地交互页。

```bash
./dani movie --input release/rapid/traces.npz --video-only --no-gif --out outputs/videos
CF_DEVICE=cpu ./dani evaluate --agile --out outputs/rapid
./dani movie --input outputs/rapid/traces.npz --html-only --out outputs/rapid
```

第十二段使用正式记录中的第 0、2、8 列。下面命令生成的 `outputs/high/fast.mp4` 对应发布的 `release/videos/high-training.mp4`，放入独立目录可保留前八段中的另一份 `fast.mp4`。

```bash
./dani movie --cases fast --methods 0 2 8 --out outputs/high --no-gif --video-only
```

### 输入格式

NPZ 使用普通数值和 Unicode 数组，禁用 pickle。下表中 S 为工况数，M 为方法数，T 为共同采样数。

|字段|形状|含义|
|---|---|---|
|`names`、`titles`|`[S]`|工况文件名和影片英文标题|
|`methods`|`[M]`|方法名称|
|`time`|`[T]`|等间隔时间，单位为秒|
|`target`|`[S,T,3]`|参考位置，单位为米|
|`pos`、`quat`|`[S,M,T,3]`、`[S,M,T,4]`|位置和 xyzw 单位四元数|
|`rpm`、`cmd_rpm`|`[S,M,T,4]`|机械转速与目标转速|
|`tv_acc`|`[S,M,T]`|从计分起点至当前 10 ms 窗口末，四路归一化转速指令总变差的平均值，预热为零|
|`rpm_max`|标量或 `[S]`|单电机转速上限|
|`score`、`valid`|`[S,T]`、`[S,M,T]`|连续的计分时间窗和各策略的有效帧掩码|
