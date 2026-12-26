# 直接策略的离线回放与视频导出

[回到用户手册](../README.md) · [Docker 配置](docker.md) · [单回合数据与回放操作](viewer.md)

## 导出两个回合

先完成 Docker 配置。假设已经训练出跟拍策略 `outputs/direct-bptt/actor.npz`，在仓库根目录执行下列命令。也可把权重路径改为自己的直接策略。评测会新建 `outputs/screening`，重跑时换一个新目录。

```bash
./cine python -m cinema.direct_eval outputs/direct-bptt/actor.npz \
  --seed 71819 --episodes 2 --seconds 80 --speed 4 --count 20 \
  --save 0 1 --out outputs/screening

./cine python -m cinema.viewer outputs/screening/flights/*/*.npz \
  --out outputs/screening/flight.html

./cine python -m cinema.showcase outputs/screening/flights/*/*.npz \
  --seconds 8 --mp4 outputs/screening/pair.mp4 --gif outputs/screening/pair.gif
```

双击 `outputs/screening/flight.html` 可以拖动时间轴、逐帧核对 CTBR 指令、切换全景和跟随视角，或跳至最小净空所在的控制周期。网页已嵌入飞行记录，可以离线使用。每个回合的指标在 `outputs/screening/episodes.csv` 中，合计见 `summary.csv`。

直接策略从 58 维观测计算推力和机体系角速度。回放读取已保存的位姿与指令，不重新运行策略。机载画面按机体姿态和固定视场投影，用来检查主体是否出画或被柱体遮挡。模型输入不包含这幅画面。

## 从长记录中剪选片段

按命令行输入文件的先后顺序播放。以下示例取同一场第 3 秒起的 5 秒和第 30 秒起的 7 秒，要求该场有效记录超过 30 秒。只给 `--mp4` 或 `--gif` 可单独导出一种格式。

```bash
clip=outputs/screening/flights/direct-bptt-4-20/0000.npz
./cine python -m cinema.showcase "$clip" "$clip" \
  --start 3 30 --seconds 5 7 --mp4 outputs/screening/windows.mp4
```

- `--start` 和 `--seconds` 分别指定起点与长度，单位为秒。各给一个数可应用到全部输入，也可以逐个指定。都省略时播放各场完整有效段。
- 起点与长度分别取最近的 20 ms 控制采样点。早停回合只显示有效帧，起点落在填充区会报错。截取至结尾时，最后一个显示帧取终态，保留接触信息。只含初态的记录显示一帧。
- MP4 为 1440 × 810、25 fps、H.264、无声。GIF 为 608 × 342，常规帧间隔 80 ms，自动循环。MP4 每两步取一帧，GIF 每四步取一帧。GIF 的片尾时长按剩余控制步计算，MP4 的单数步尾段最多延长 20 ms。两种格式共用一次渲染，适合用 MP4 保存整场、GIF 展示短片。
- 左图青色为飞行轨迹，金色为主体，淡线为记录中后续的真实轨迹。机身图标按四元数旋转并放大，比例尺对应左图投影平面。右图标出机载视角中的主体中心和可见状态。时间读数沿用原始回合时钟，进度条对应当前片段。画面上的速度为无人机速度，`CAP` 表示主体轨迹的速度上限。

## 记录兼容性

直接策略的 NPZ 沿用[单回合格式](viewer.md#单回合数据)，省去 `ref` 与 `desired`，可附加字符串标量 `policy` 标记权重名称。网页和视频会隐藏参考线，网页同时省去参考位置误差。零半径的柱体槽位作为填充跳过。记录有 T 帧状态时可保存 T 条指令，或只保存 T−1 条实际执行的指令，后者在终帧沿用最后一条指令显示。

网页可以同时加载带参考与直接策略记录。直接策略的百分比与 `cinema.direct_eval` 一致，初态用于显示，统计从首次执行动作后开始，到首次接触所在的控制周期末为止。带参考记录沿用原评测口径，包含初态。视频片段用于查看动作，整组成绩请以全部评测回合为准。
