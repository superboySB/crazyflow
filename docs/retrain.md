# 从实验配置重新训练

在仓库根目录运行 `cinema.retrain`，传入一个或多个含 `config.json` 的实验目录。默认只检查配置、权重与输出路径，按执行顺序打印命令，不创建目录或启动训练。

```bash
./cine python -m cinema.retrain assets/paper/closure assets/paper/amp-powerloop \
  --out outputs/refit
```

这两个实验共享 `il-powerloop`。工具会先训练一次 `il-powerloop`，再将新生成的 `outputs/refit/il-powerloop/actor.npz` 分别交给 `closure` 的 `--refine` 和 `amp-powerloop` 的 `--init`。若配置使用 `stage1.npz` 等阶段权重，也会保留原文件名。每一级依赖都在当前实验的同级目录中查找。

确认命令后，使用 `--execute` 逐个启动训练。将示例中的 `GPU=0` 改成可用的宿主机显卡编号。

```bash
GPU=0 ./cine python -m cinema.retrain assets/paper/closure assets/paper/amp-powerloop \
  --out outputs/refit --execute
```

若只想重训最后一步，可用 `--frozen-parents` 直接读取已发布的上游权重。下面的命令只训练 `closure`。

```bash
GPU=0 ./cine python -m cinema.retrain assets/paper/closure \
  --out outputs/refit-frozen --frozen-parents --execute
```

- 冻结上游时，先用配置中的 SHA-256 核对原权重。重新训练上游时，后续步骤使用刚生成的权重，不要求文件哈希与原实验一致。所有涉及教师模型的训练步骤都会先校验教师权重。
- 每个实验写入 `<输出目录>/<实验名>/`，保留训练配置、指标、TensorBoard 日志和权重。任一目标子目录已存在时，整批训练会在启动前停止。训练中途失败也会保留已生成的文件，重试时请另选输出目录。
