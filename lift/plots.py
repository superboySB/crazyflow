"""Rebuild the paired test tables and figures with only the committed release."""

import argparse
import json
from pathlib import Path

import numpy as np

NAMES = {
    "recovery": "定点恢复",
    "figure_eight": "八字跟踪",
    "recovery-heavy": "重载恢复",
    "recovery-noisy": "噪声恢复",
}
SHORT = {
    "recovery": "Recovery",
    "figure_eight": "Figure eight",
    "recovery-heavy": "20 g load",
    "recovery-noisy": "Noise",
}
COLOR = {
    "residual": "#67dfc7",
    "tuned": "#ffaa7b",
    "ippo": "#ecd474",
    "compact": "#89c4ff",
    "geometric": "#9faeca",
}
LABEL = {
    "residual": "PPO / 8,192",
    "compact": "PPO / 4,096",
    "geometric": "Geometry",
    "ippo": "IPPO / 8,192",
    "tuned": "PPO + CEM",
}
BG = "#0a1828"
CARD = "#122a40"
INK = "#f3f6fb"
DIM = "#a7c4dd"


def read(path):
    return json.loads(path.read_text())


def read_runs(root, meta):
    runs = {}
    for tag in meta["selected"]:
        if "_" in tag:
            method, seed = tag.split("_")
            folder = root / method / seed
            runs[tag] = read(folder / "config.json"), read(folder / "selection.json")
    return runs


def nice(a, title):
    a.set_title(title, loc="left", fontsize=14, pad=13, weight="bold")
    a.grid(axis="y", color="#2a435d", linewidth=0.7)
    a.set_axisbelow(True)
    a.spines[:].set_visible(False)
    a.tick_params(axis="both", colors=DIM, length=0, pad=7)


def plots(out, runs, meta, speed):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": CARD,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": DIM,
            "axes.labelpad": 7,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.7))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.09, wspace=0.22, hspace=0.45)
    fig.text(
        0.078, 0.944, "CrazyMARL    /    Two-quad payload transport", fontsize=20, weight="bold"
    )
    fig.text(0.97, 0.948, "MJX    ·    250 Hz", fontsize=11, color=DIM, ha="right")
    a, b, c, d = axes.flat
    nice(a, "Validation    /    final 1 s within 20 cm")
    nice(b, "Frozen policy    /    tuning gains")
    for tag, (_, run) in runs.items():
        method, seed = tag.split("_")
        xs = [r["step"] for r in run["history"]]
        highlight = run["best"]
        tuned = method == "tuned"
        ax = b if tuned else a
        key, factor = ("quality", 1) if tuned else ("within20", 100)
        label = "Seed " + seed if tuned else LABEL[method] if seed == "11" else ""
        color = (
            COLOR[method]
            if not tuned
            else {"11": "#ffaa7b", "29": "#67dfc7", "47": "#89c4ff"}.get(seed, INK)
        )
        ax.plot(
            xs,
            [r[key] * factor for r in run["history"]],
            label=label,
            color=color,
            alpha=1 if tuned or seed == "11" else 0.4,
            lw=1.8,
        )
        ax.scatter(highlight["step"], factor * highlight[key], color=color, s=20, zorder=3)
    a.set(xlabel="Policy updates", ylabel="Success (%)", ylim=(-2, 102))
    b.set(xlabel="CEM iteration  ·  0 = unmodified", ylabel="Validation score")
    for ax in (a, b):
        if ax.lines:
            ax.legend(fontsize=9, ncol=3, loc="upper center" if ax is a else "lower center")
    nice(c, "Held-out trials    /    success by scene")
    methods = [m for m in LABEL if m in meta["methods"]]
    names = list(meta["results"])
    width = 0.82 / len(methods)
    for i, m in enumerate(methods):
        tags = [t for t in meta["selected"] if t.split("_")[0] == m]
        scores = np.array([[meta["results"][n][t]["success"] for n in names] for t in tags]) * 100
        x = np.arange(len(names)) + width * (i - (len(methods) - 1) * 0.5)
        c.bar(x, scores.mean(0), label=LABEL[m], width=width * 0.92, color=COLOR[m])
        if len(tags) > 1:
            c.vlines(x, scores.min(0), scores.max(0), color=INK, lw=1.2)
    c.set_xticks(range(len(names)), [SHORT[n] for n in names])
    c.set_ylabel("Success (%)")
    c.set_ylim(0, 128)
    c.set_yticks([0, 25, 50, 75, 100])
    c.legend(fontsize=8, ncol=3, loc="upper center", columnspacing=1.3)
    nice(d, "Policy + physics    /    no reset or optimizer")
    worlds = [run["worlds"] for run in speed["samples"]]
    rates = [run["rate"] * 1e-6 for run in speed["samples"]]
    d.bar(range(len(worlds)), rates, color=COLOR["compact"], width=0.52)
    d.set_xticks(range(len(worlds)), [f"{n:,}" for n in worlds])
    d.set(xlabel="Parallel worlds", ylabel="Million world steps / s", ylim=(0, max(rates) * 1.18))
    for i, v in enumerate(rates):
        d.text(i, v + max(rates) * 0.035, f"{v:.2f}", ha="center", weight="bold")
    fig.savefig(out / "results.png", dpi=155)
    plt.close(fig)


def pct(x):
    return f"{x * 100:.1f}%"


def meters(x):
    return "—" if x is None else f"{x:.3f}"


def pair(a, b, rng):
    cases = np.bincount((~a) * 2 + (~b), minlength=4)
    samples = rng.multinomial(len(a), cases / len(a), size=10000)
    low, high = np.quantile((samples[:, 1] - samples[:, 2]) * 100 / len(a), [0.025, 0.975])
    delta = (cases[1] - cases[2]) * 100 / len(a)
    return "|".join(map(str, cases)) + f"|{delta:+.1f}|[{low:+.1f}, {high:+.1f}]"


def report(root, out, meta, runs, speed, records):
    lines = [
        "# 双机测试与逐局审计",
        "",
        "![验证、任务和吞吐](results.png)",
        "",
        "左上浅线为另两次 8,192 环境训练。点按综合验证分选取，未必是达标率最高处。"
        "左下柱高为同方法各训练种子的平均达标率，白线是最小到最大值，几何反馈和单种子方法无白线。",
        "",
        "## 验证选模与计算开销",
        "",
        "|控制器|最优步 / 末步|验证分|验证达标|末步验证达标|采样步数|阶段耗时 s|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, (cfg, h) in runs.items():
        best, last = h["best"], h["history"][-1]
        n = cfg["groups"] * cfg["batch"] if "groups" in cfg else cfg["envs"] * cfg["chunks"]
        steps = n * cfg["iterations"] * cfg["horizon"]
        lines.append(
            f"|{name}|{best['step']} / {last['step']}|{best['quality']:.4f}|"
            f"{pct(best['within20'])}|{pct(last['within20'])}|{steps:,}|{last['wall_s']:.1f}|"
        )
    lines.extend(
        [
            "",
            "步数按环境计，两架飞机共同完成一步。时间计入循环内编译和验证，排除容器启动和此前的初始化。"
            "同一命令内后续种子复用编译。调参行只记冻结网络后的额外开销。",
            "",
            "## 独立测试",
            "",
            f"随机键 `{meta['key']}`，每格 {meta['count']} 局。八字用前 2 秒后的位置 RMSE，"
            "其他场景用末秒平均位置误差。达标要求全程未终止且误差低于 0.35 m 或 0.20 m。"
            "严格达标统一取 0.10 m。条件误差只对存活局取上述误差的均值，空集用横线。"
            "惩罚误差对全部局、全部步取均值，距离上限及终止起每一步均计 3 m。",
            "",
            "失败计数依次为机间距离过近、机体低于载荷、触地、翻转、数值异常。"
            "一局只计首个终止时刻的一类，右列另列存活但精度不足的局数。",
        ]
    )
    for name, m in meta["results"].items():
        key = "rmse" if name == "figure_eight" else "final"
        lines.extend(
            [
                "",
                "### " + NAMES[name],
                "",
                "|控制器|达标局数|达标|严格达标|存活|条件误差 m|惩罚误差 m|失败计数|精度不足|",
                "|---|---:|---:|---:|---:|---:|---:|---|---:|",
            ]
        )
        for tag, r in m.items():
            good = int(records[f"{name}__{tag}__success"].sum())
            miss = meta["count"] - good - sum(r["failures"])
            lines.append(
                f"|{tag}|{good}|{pct(r['success'])}|{pct(r['strict'])}|"
                f"{pct(r['survived'])}|{meters(r[key])}|{meters(r['penalized'])}|"
                f"{' / '.join(map(str, r['failures']))}|{miss}|"
            )
    lines.extend(
        [
            "",
            "## 同一起点的净收益",
            "",
            "每行以 `residual_11` 为左侧。末两列为左减右的达标率差（百分点）"
            "及按起点成对重采样的 95% 百分位区间。"
            "四种配对结果按观察频率做 10,000 次多项式重采样，随机种子 9167。"
            "仅反映这组冻结策略的起点抽样波动，"
            "不代表跨训练种子不确定性。扰动由状态派生，同起点不保证后续冲击相同。",
            "",
            "|场景|右侧|双达标|仅左|仅右|均未达标|差值|95% 区间|",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    rng = np.random.default_rng(9167)
    for name, results in meta["results"].items():
        anchor = records[f"{name}__residual_11__success"]
        for tag in ["geometric", "ippo_11", "compact_11", "tuned_11"]:
            if tag in results:
                other = records[f"{name}__{tag}__success"]
                lines.append(f"|{NAMES[name]}|{tag}|{pair(anchor, other, rng)}|")
    lines.extend(
        [
            "",
            "## 推力余量诊断",
            "",
            "将每机的四桨最大推力相加，取两机较小值。再除以单机自重与均摊载荷的重力，得到静态推重比。"
            "以 1.20 分组报告达标数。这里忽略绳角、姿态与各桨力矩平衡，"
            "分组只是相关性诊断。",
            "",
            "|场景|控制器|较弱机推重比 < 1.20|较弱机推重比 ≥ 1.20|",
            "|---|---|---:|---:|",
        ]
    )
    for name, cfg in meta["scenarios"].items():
        weak = records[f"{name}__initial__thrust"].sum(-1).min(-1)
        low = weak < 1.2 * 9.81 * (0.0335 + cfg["payload_mass"] * 0.5)

        def ratio(good, mask):
            return (
                f"{good[mask].sum()} / {mask.sum()}（{pct(good[mask].mean())}）"
                if mask.any()
                else "—"
            )

        for tag in ("residual_11", "tuned_47"):
            if tag in meta["selected"]:
                good = records[f"{name}__{tag}__success"]
                lines.append(f"|{NAMES[name]}|{tag}|{ratio(good, low)}|{ratio(good, ~low)}|")
    lines.extend(
        [
            "",
            "## 吞吐",
            "",
            f"{speed['device']}，JAX {speed['jax']}。"
            f"固定同一模型，批量重置后从该批起点重复测 {speed['horizon']} 步。"
            "先预热 3 次，逐次同步设备后计时。无中途重置与反向传播。分位数对耗时计算。",
            "",
            "|环境数|重复|耗时中位数 ms|P90 ms|每秒环境步|",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for r in speed["samples"]:
        t = np.array(r["seconds"]) * 1000
        lines.append(
            f"|{r['worlds']:,}|{len(t)}|{np.median(t):.2f}|"
            f"{np.quantile(t, 0.9):.2f}|{r['rate']:,.0f}|"
        )
    lines.extend(official(root, meta))
    lines.extend(fleet(root))
    (out / "results.md").write_text("\n".join(lines) + "\n")


def official(root, meta):
    base = root / "official"
    tags = [tag for tag in meta["selected"] if tag != "geometric"]
    dirs = {tag: base.joinpath(*tag.split("_")) for tag in tags}
    if not all((path / "reference.json").exists() for path in dirs.values()):
        return []
    lines = [
        "",
        "## 原版 TFLite 批量推理",
        "",
        "官方默认泛化配置为 0.30 m 缆绳、10 g 载荷、10 s、种子 0。"
        "每行 1,000 局。原式只检查首次终止步是否大于 999（从零计）。"
        "完整指首个终止位于强制结束的末步。达标还要求末秒误差低于 0.20 m。",
        "",
        "|控制器|官方原式|完整|达标|完整局末秒误差 m|",
        "|---|---:|---:|---:|---:|",
    ]
    passed = {}
    for tag, path in dirs.items():
        r = read(path / "reference.json")
        with np.load(path / "reference.npz") as data:
            last = data["late"]
            passed[tag] = last < 0.2
            avg = float(np.nanmean(last)) if np.any(np.isfinite(last)) else None
        lines.append(
            f"|{tag}|{r['first_done_after_batch']}|{r['no_early_done']}|"
            f"{r['recovery']}|{meters(avg)}|"
        )
    lines.extend(
        [
            "",
            "同一个训练种子下，以调参后为左、调参前为右，按完整且达标配对。",
            "",
            "|训练种子|双达标|仅调参后|仅调参前|均未达标|差值（百分点）|95% 区间|",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    rng = np.random.default_rng(9167)
    for seed in meta["seeds"]:
        name = "tuned_" + str(seed)
        if name in passed and "residual_" + str(seed) in passed:
            lines.append(
                f"|{seed}|" + pair(passed[name], passed["residual_" + str(seed)], rng) + "|"
            )
    tasks = ("ippo", "residual", "tuned")
    if all((root / "cable35" / m / "11/reference.json").exists() for m in tasks):
        lines.extend(
            [
                "",
                "## 绳长敏感性",
                "",
                "固定三份种子 11 模型、官方种子 0 和 1,000 局，仅修改缆绳长度。"
                "统计 10 秒无提前终止且末秒误差低于 20 cm 的局数。"
                "上游按绳长采样飞机相对位置，所以同随机键也会改变起点的实际几何。",
                "",
                "|模型|30 cm 达标|35 cm 达标|35 cm 减 30 cm（百分点）|",
                "|---|---:|---:|---:|",
            ]
        )
        for method in tasks:
            a, b = [read(root / d / method / "11/reference.json") for d in ("official", "cable35")]
            lines.append(
                f"|{method}_11|{a['recovery']}|{b['recovery']}|"
                f"{(b['recovery'] - a['recovery']) * 0.1:+.1f}|"
            )
    return lines


def fleet(root):
    tasks = {"single": "单机吊载", "trio": "三机吊载", "free": "单机空载"}
    if not all((root / ("test-" + task) / "outcomes.npz").exists() for task in tasks):
        return []
    lines = [
        "",
        "## 不同机数的直接迁移与专训",
        "",
        "专训均采用种子 11，每轮 4,096 个环境。迁移沿用双机残差种子 11，冻结策略和原始增益。"
        "每项仅单种子，训练预算与双机不同。",
        "",
        "|任务|每轮步数|环境步数|最优轮|验证达标|验证分|耗时 s|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, name in tasks.items():
        hist = read(root / tag / "11" / "selection.json")
        cfg = read(root / tag / "11" / "config.json")
        best = hist["best"]
        n = cfg["iterations"] * cfg["horizon"] * cfg["envs"]
        lines.append(
            f"|{name}|{cfg['horizon']}|{n:,}|{best['step']}|"
            f"{pct(best['within20'])}|{best['quality']:.4f}|{hist['history'][-1]['wall_s']:.1f}|"
        )
    lines.extend(
        [
            "",
            "按定点和八字各自的达标阈值计分。三种控制器在相同起点测试，"
            "末两列统计两套学习策略的分歧。",
            "",
            "|任务|场景|试验局数|几何达标|双机迁移达标|专训达标|仅迁移达标|仅专训达标|",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tag, name in tasks.items():
        base = root / ("test-" + tag)
        with np.load(base / "outcomes.npz") as data:
            for case in read(base / "scores.json")["results"]:
                title = NAMES.get(case, "空载恢复")
                a, b, c = [
                    data[f"{case}__{m}__success"] for m in ("geometric", "transfer_11", tag + "_11")
                ]
                lines.append(
                    f"|{name}|{title}|{len(a)}|{pct(a.mean())}|{pct(b.mean())}|"
                    f"{pct(c.mean())}|{(b & ~c).sum()}|{(c & ~b).sum()}|"
                )
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("release"))
    p.add_argument("--out", type=Path, default=Path("outputs/analysis"))
    args = p.parse_args()
    root, out = args.root, args.out
    out.mkdir(exist_ok=True, parents=True)
    speed = read(root / "scale.json")
    meta = read(root / "test/scores.json")
    runs = read_runs(root, meta)
    plots(out, runs, meta, speed)
    with np.load(root / "test/outcomes.npz") as records:
        report(root, out, meta, runs, speed, records)
    print(out / "results.md", out / "results.png")


if __name__ == "__main__":
    main()
