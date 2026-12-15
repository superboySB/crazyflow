# 用 ScaleNav 的训练入口检查 Crazyflow 回放

目标是检验两类视频能否经过官方 Wan VAE 编码，并由原版训练器读取。脚本只调用 `--check-data`，不会启动 5B 模型优化。上游的 T5、DiT 权重不参与此检查。

## 输入准备

在仓库根目录执行，设 `NAV_ROOT` 为数据盘工作目录，`SN` 为 [ScaleNav 固定提交](https://github.com/MachEmbodied/ScaleNav/tree/40b74e2e83948d76623d17067d7644a46a6d08dc) 的本地目录。先参考[数据说明](data.md)准备 Internet smoke 包及公开的训练场景 `0007_840137`，用 Crazyflow 仿真环境生成视频。已有对应回放时可直接跳到下一节。下面给独立回放分配单独目录，以免覆盖别的场景索引。

```bash
export SN="$NAV_ROOT/refs/ScaleNav"
export PYTHONPATH="$PWD:$SN/src"
export SAMPLE="$NAV_ROOT/data/cache-example"
python -m scale_nav.assets internet --source "$SN" --output "$SAMPLE" --smoke
python -m scale_nav.assets public --source "$SN" --output "$SAMPLE" --scene 0007_840137
python -m scale_nav.replay --source "$SN" --data "$SAMPLE" \
    --output "$SAMPLE/simulation" --scene 0007_840137
```

`SAMPLE` 下应有 `internet/{videos.jsonl.gz,train-smoke.tar}`、`simulation/{awm_meta.jsonl,train.txt}` 和对应的视频、动作文件。脚本交叉核对原始训练划分、示教键、指令、帧数、动作和文件路径，保存所选视频的 SHA-256。旧缓存与新视频不符时应另选输出目录。Internet 样本从原始包重新解出，避免使用另一台机器生成的 YAML 绝对路径。

## 在教师环境中运行

使用[教师环境](teacher.md)准备好的 `Wan2.2_VAE.pth`，补装配置解析依赖。一次映射一张 GPU，已用容器映射时省略额外的 `CUDA_VISIBLE_DEVICES` 设置。

```bash
python -m pip install omegaconf==2.3.0 antlr4-python3-runtime==4.9.3
export PYTHONPATH="$PWD:$SN/src"
export CHECK="$NAV_ROOT/runs/cache-smoke"
mkdir -p "$CHECK"
set -o pipefail
python scripts/check_caches.py --source "$SN" --data "$SAMPLE" \
    --base-model "$NAV_ROOT/models/Wan2.2-TI2V-5B" --output "$CHECK" \
    2>&1 | tee "$CHECK/check.log"
cat "$CHECK/summary.json"
```

默认取 `0007_840137` 按示教键排序的前四条训练示教。可通过 `--scene` 和 `--count 2|3|4` 调整。缓存目录中的 `train.txt` 只含选定的键。脚本依次运行 `awm.scripts.precompute_nav_t2v_latents`、`awm.scripts.precompute_nav_wam_latents` 和 `awm.cli train --stage posttrain --check-data --workers 0`。视频与动作缓存各自保存 manifest、编码器指纹和分块文件。检查通过后写出 `summary.json`。

## 实测范围

在单张 RTX PRO 5000 72GB 上使用 PyTorch 2.11.0+cu128、BF16、每块 9 帧和编码批量 4。官方 Internet smoke 的 14 个视频共 17 段，缓存得到 25 个视频块。Crazyflow 3DGS 回放的 `far_v070/0007_840137` 下 `seg_00000`、`seg_00001`、`seg_00002`、`seg_00005` 共 4 条示教，得到 23 个动作块。两类缓存的 `complete` 均为真。

官方 `align` 与 `joint` 均输出 `data_checked=true`，样本来源的分块数为 `[25, 23]`，取到的 latent 形状为 `[1, 48, 3, 18, 32]`。两个进程在退出时均提示 NCCL 进程组未显式销毁，退出码为 0，进程退出后该卡显存占用恢复为 0 MiB。检查范围是缓存生成、来源绑定与批次读取，不涵盖模型前向、梯度更新或收敛性。

## 单步梯度检查

`scripts/check_alignment.py` 用发布的最终策略和一个含历史的动作块，调用上游 `FlowObjective`、`set_trainable` 与 AdamW 完成一次更新。关闭单样本的文本丢弃，核对非空语言、有效历史、动作掩码、梯度和动作头参数变化。检查进程不写模型，教师服务仍使用原始权重。这一步不替代从 P1 开始的完整对齐训练。

```bash
python scripts/check_alignment.py --checkpoint "$NAV_ROOT/models/ScaleNav" \
    --base-model "$NAV_ROOT/models/Wan2.2-TI2V-5B" \
    --video-cache "$CHECK/video-cache" --action-cache "$CHECK/action-cache" \
    --action-meta "$CHECK/awm_meta.jsonl" --action-split "$CHECK/train.txt" \
    --output "$NAV_ROOT/runs/align/summary.json"
```

## 扩展到公开训练划分

准备好公开场景后用 `./nav replay --available` 重建索引。下列命令只编码 `train.txt` 中列出的示教，保留验证集用于后续诊断。输出到独立目录，避免与小规模检查的清单混用。

```bash
export SIM="$NAV_ROOT/data/simulation"
export PUBLIC="$NAV_ROOT/runs/cache-public"
python -m awm.scripts.precompute_nav_wam_latents \
    --meta_path "$SIM/awm_meta.jsonl" --data_root "$SIM" --split_file "$SIM/train.txt" \
    --pretrained_model_path "$NAV_ROOT/models/Wan2.2-TI2V-5B" \
    --output_dir "$PUBLIC/action-cache" --encode_batch_size 8
python -m awm.cli train --stage posttrain --base-model "$NAV_ROOT/models/Wan2.2-TI2V-5B" \
    --video-cache "$CHECK/video-cache" --action-cache "$PUBLIC/action-cache" \
    --action-meta "$SIM/awm_meta.jsonl" --action-split "$SIM/train.txt" \
    --output "$PUBLIC/check-data" --check-data --workers 0
```

这里的视频缓存沿用前文 17 段 Internet smoke。全量 Internet 原片与分段标注可单独使用 `./nav assets internet` 准备。
