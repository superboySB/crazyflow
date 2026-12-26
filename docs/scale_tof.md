# 四向 ToF 策略如何接入同场评测

[首页](../README.md) · [JAX 策略与飞控适配](../rgb_yopo/scale_tof.py) · [共享评分](../rgb_yopo/compare.py) · [测试](../tests/test_rgb_scale.py) · [权重提取和跨框架校验](../scripts/convert_scale_tof.py)

## 哪三个模型参与比较

本次任务给定目标位置，使用 [ScaleNav 独立低层避障的接口](https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/scripts/check_tof_rooms.py)。上层语言指令、视觉航点估计、脱困逻辑和模型停车判断均不参与。表中三项均使用冻结参数，直接读取本仓库的 NPZ 即可复飞。

| 评测名 | 来自 [scale-nav 39ca598](https://github.com/superboySB/crazyflow/tree/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/assets/tof) | 在线计算 |
| --- | --- | --- |
| [`scale`](../assets/rgb_yopo/compare/scale.npz) | `transition-progress-static.pt` | 航点导航部署的四向避障底座。保留动作代价、风险调整和侧移连续性，在线关闭前向预测 |
| [`jepa`](../assets/rgb_yopo/compare/scale_jepa.npz) | `transition-paired.pt` | 等预算 JEPA，镜像投票，并预测 11 个候选动作执行后的表征与下一拍直接跟踪的代价 |
| [`bc`](../assets/rgb_yopo/compare/scale_bc.npz) | `supervised-paired.pt` | 与上行配对的监督学习基线，共用镜像投票和控制配置，未训练或调用前向预测 |

[ScaleNav 的航点试验](https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/docs/refocus.md)和 [aer-jepa 的航点试验](https://github.com/superboySB/crazyflow/blob/12fc913e4b2448c6893e7b1297955f9f22a95d96/aer/field/SETUP.md)共享第一行底座。两支的上层 BC 与 JEPA 比赛也共享该底座。要比较低层训练目标，应看后两行。[dani-jepa](https://github.com/superboySB/crazyflow/tree/fde8967b225be1e8411af474a8e39d57b5784902)研究 RGB 穿孔，输出和任务目标不同，未将其历史成绩计入本表。

## 输入、候选与控制时序

- 沿用[四向测距射线](https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/scale_nav/tof.py)。前、右、后、左各一张 8 × 8 欧氏距离图，65° 对角视场，光心在机体中心。传感器随偏航旋转，始终水平。量程 4 m，无命中填 4 m。原分支按 2 cm 步长在 3DGS 体素网格中测距，这里统一对[飞行场景实体](../rgb_yopo/ranging.py)作解析求交。输入分布因此有所改变。
- 另给当前水平机体系下的目标位移、直接跟踪命令和上一拍下发的命令。首拍历史为零。网络无法访问碰撞判定、地图或可行路线。最小量程读数达到 1.6 m 或建议平移不超过 2 cm 时，原命令直接通过。其他情况由[原策略](https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/scale_nav/tof_guard.py)在直接跟踪和左右各五种动作中选取一个。
- 每 250 ms 下发前移米数、右移米数和顺时针转角弧度。直接跟踪的最大前移为 0.14 m/拍，对应名义巡航约 0.56 m/s。策略以起点高度为垂直目标，真实高度随旋翼响应变化。命令不做提速，按首次到达、接触或超时统一终止。成功率、效率和速度应一起读。
- [原飞控](https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/scale_nav/flight.py)以 100 Hz 更新状态参考，500 Hz 积分。本次使用 [50 Hz CTBR 跟踪器](../rgb_yopo/pilot.py)与 [150 Hz 旋翼积分](../crazyflow/physics.py)。两次决策相隔 37、38 个物理步交替，每 0.5 秒执行 25 个 CTBR 指令和 75 个物理步。第 37 步取得的新观测在下一次 CTBR 更新时生效。位置、速度、姿态与桨速全程连续。

### 为什么需要平滑速度参考

直接把步长除以 0.25 s 作为瞬时速度参考，会在换向时产生剧烈的姿态振荡。适配器保留原策略位移与转角的物理单位，用 2.92 s⁻¹ 的一阶响应把当前水平速度 `v0` 过渡到命令速度 `u`。每拍从实测位置 `p0` 开始，跟踪参考为

```text
v(t) = u − (u − v0) exp(−2.92t)
p(t) = p0 + ut − (u − v0)(1 − exp(−2.92t)) / 2.92
a(t) = 2.92 (u − v0) exp(−2.92t)
```

在 0.25 s 内的参考平均速度中，新速度约占 29%，对应原策略预测器的当拍动作系数 0.29。偏航采用目标角度插值与角速度前馈。这里的 29% 是跟踪参考的设计值，实际路径由飞行动力学产生。相同策略在原飞控下的结果可能不同。

## 直接复飞

```bash
./rgb-yopo python -m pytest -q tests/test_rgb_scale.py
GPU=0 ./rgb-yopo compare --split test --cases scale jepa bc --out outputs/tof-three
```

[原独立评测](https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/docs/tof_forks.md)使用 45 个重建房间、1.6–5 m 路线、直通与受阻各半。该任务按导航网格判定接触，距离终点 0.75 m 且当前动作结束才算到达，25 s 超时。本分支把三套权重放回与 RGB 相同的测试环境，按统一的三维实体球碰撞与逐物理步到达规则计分。跨分支的历史成功率不直接参与排名。

## 可选的跨框架核验

只在需要核验权重来源时执行。下列命令从固定分支快照加载源模型，在单独的 PyTorch 容器中提取推理张量，再用本分支的 CPU 容器逐张量比对。所有模型均保留已用到的参数与决策设定，在线不调用的前向头省略。输入 PT 的 SHA-256 保存在[脚本](../scripts/convert_scale_tof.py)中。构建校验镜像需联网，已有包含 NumPy 和 PyTorch 2.11 的镜像可跳过构建，替换镜像名即可。

```bash
docker build -t crazyflow:scale-export - <<'DOCKER'
FROM python:3.12-slim-bookworm
RUN python -m pip install --no-cache-dir numpy && \
    python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
DOCKER

rev=39ca5980cbe8a19fe6b389bbcc1dbff0d5911886
git cat-file -e "$rev^{commit}" 2>/dev/null || git fetch --depth=1 origin "$rev"
mkdir -p outputs/scale-source
git archive "$rev" scale_nav assets/tof | tar -x -C outputs/scale-source
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work/outputs/scale-source \
  -v "$PWD:/work" -w /work --entrypoint python crazyflow:scale-export \
  scripts/convert_scale_tof.py --source outputs/scale-source/assets/tof --out outputs/scale-check
./rgb-yopo python -m scripts.convert_scale_tof --out outputs/scale-check
```

输出目录需要是新路径。固定随机种子 711，每组对比 2,048 个输入，覆盖开阔区域、停车、左移或右移历史及一般随机测距。CPU 上的源 PyTorch 与 JAX 最大绝对动作误差为 2.98 × 10⁻⁸，三组均小于 10⁻⁶ 的检查阈值。该校验覆盖观测到动作的计算。传感器几何、控制转换和旋翼积分另由本分支的测试检查。
