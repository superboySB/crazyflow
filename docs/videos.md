# 录像索引

[返回用户手册](../README.md) · [判据与采集方法](training.md)

先完成手册的 Docker 配置。点击任一缩略图打开 MP4。原版录像用 Isaac Lab 的渲染器，它以 30 fps 写入每秒 100 步的仿真。重绘录像使用已保存的位姿、原版误差和目标，每四个控制步采一帧，按 25 fps 原速播放。第一帧时间为 0.01 秒。第一个回合结束时截断。机身和视线外连接件只做几何示意。

## 原版 Isaac Lab

[1.4 kg 单机位](../release/videos/isaac.mp4) · [2.0 kg 积分控制](../release/videos/native-trimmed.mp4)

~~~bash
CF_FOCUS=1 CF_OUTPUT=single ./dani movie --num_envs 1 --checkpoint /work/release/models/design4096/best.json --seed 86214 --save_plots --video_length 1000
CF_FOCUS=1 CF_MASS=2.0 CF_OUTPUT=best-film ./dani movie --num_envs 1 --checkpoint /work/release/models/trimmed.json --seed 60419 --save_plots --video_length 1998
~~~

## 实测位姿回放

下表按场景列出样例。同一种子、同一编号使用相同目标。主试验为种子 86214，附加积分对照为 60419。仪表显示实时位置和姿态误差，虚线标注常规阈值。角度用弧度表示。

| 方案 | 质量 | 编号 | 缩略图 |
| --- | ---: | ---: | --- |
| 短训 MAPPO | 1.4 kg | 0 | [![短训 MAPPO](../release/videos/orig.png)](../release/videos/orig.mp4) |
| 固定反馈 | 1.4 kg | 0 | [![固定反馈](../release/videos/geometric.png)](../release/videos/geometric.mp4) |
| 2048 路搜索 | 1.4 kg | 0 | [![2048 路搜索](../release/videos/medium.png)](../release/videos/medium.mp4) |
| 4096 路搜索 | 1.4 kg | 0 | [![4096 路搜索](../release/videos/learned.png)](../release/videos/learned.mp4) |
| 轻载 | 1.2 kg | 5 | [![轻载](../release/videos/light.png)](../release/videos/light.mp4) |
| 固定反馈重载超差 | 1.6 kg | 1 | [![固定反馈重载超差](../release/videos/heavy-miss.png)](../release/videos/heavy-miss.mp4) |
| 搜索后重载 | 1.6 kg | 1 | [![搜索后重载](../release/videos/heavy.png)](../release/videos/heavy.mp4) |
| 积分对照组 | 1.4 kg | 0 | [![积分对照组](../release/videos/plain-1.4.png)](../release/videos/plain-1.4.mp4) |
| 积分补偿 | 1.4 kg | 0 | [![积分补偿](../release/videos/trimmed-1.4.png)](../release/videos/trimmed-1.4.mp4) |
| 积分补偿重载 | 2.0 kg | 1 | [![积分补偿重载](../release/videos/trimmed-2.0.png)](../release/videos/trimmed-2.0.mp4) |
| 长训 MAPPO，2048 路 | 1.4 kg | 0 | [![长训 MAPPO，2048 路](../release/videos/fast.png)](../release/videos/fast.mp4) |
| 长训 MAPPO，4096 路 | 1.4 kg | 0 | [![长训 MAPPO，4096 路](../release/videos/wide.png)](../release/videos/wide.mp4) |

在项目根目录运行以下命令。只复现一个场景时选相应一行。

~~~bash
CF_DEVICE=cpu ./dani replay release/trials/orig-1.4/trials.npz --env 0 --caption 'Original MAPPO    /    32 updates    /    1.40 kg' --out outputs/videos/orig.mp4
CF_DEVICE=cpu ./dani replay release/trials/geometric-1.4/trials.npz --env 0 --caption 'Initial feedback    /    1.40 kg' --out outputs/videos/geometric.mp4
CF_DEVICE=cpu ./dani replay release/trials/design2048-1.4/trials.npz --env 0 --caption 'CEM    /    2,048 worlds    /    1.40 kg' --out outputs/videos/medium.mp4
CF_DEVICE=cpu ./dani replay release/trials/design4096-1.4/trials.npz --env 0 --caption 'CEM    /    4,096 worlds    /    1.40 kg' --out outputs/videos/learned.mp4
CF_DEVICE=cpu ./dani replay release/trials/design4096-1.2/trials.npz --env 5 --caption 'CEM    /    4,096 worlds    /    1.20 kg' --out outputs/videos/light.mp4
CF_DEVICE=cpu ./dani replay release/trials/geometric-1.6/trials.npz --env 1 --caption 'Initial feedback    /    1.60 kg' --out outputs/videos/heavy-miss.mp4
CF_DEVICE=cpu ./dani replay release/trials/design4096-1.6/trials.npz --env 1 --caption 'CEM    /    4,096 worlds    /    1.60 kg' --out outputs/videos/heavy.mp4
CF_DEVICE=cpu ./dani replay release/integral/extra-plain-1.4/trials.npz --fine --env 0 --caption 'CEM alone    /    1.40 kg    /    Seed 60419' --out outputs/videos/plain-1.4.mp4
CF_DEVICE=cpu ./dani replay release/integral/extra-trimmed-1.4/trials.npz --fine --env 0 --caption 'CEM with integral feedback    /    1.40 kg    /    Seed 60419' --out outputs/videos/trimmed-1.4.mp4
CF_DEVICE=cpu ./dani replay release/integral/extra-trimmed-2.0/trials.npz --fine --env 1 --caption 'CEM with integral feedback    /    2.00 kg    /    Seed 60419' --out outputs/videos/trimmed-2.0.mp4
CF_DEVICE=cpu ./dani replay release/trials/fast-1.4/trials.npz --env 0 --caption 'Tuned MAPPO    /    2,048 worlds    /    1.40 kg' --out outputs/videos/fast.mp4
CF_DEVICE=cpu ./dani replay release/trials/wide-1.4/trials.npz --env 0 --caption 'Tuned MAPPO    /    4,096 worlds    /    1.40 kg' --out outputs/videos/wide.mp4
~~~
