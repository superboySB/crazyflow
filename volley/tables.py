"""Printable paired tables computed from validation logs and held-out test records."""

from . import evaluate
from .storage import read

TASK = {"attack": "二次进攻", "juggle": "双机颠球", "duel": "一对一"}
METRIC = {
    "attack": (("target", "目标"), ("down", "向下"), ("strict", "同时"), ("error", "终点误差 m")),
    "juggle": (
        ("high", "合格次数"),
        ("survive", "存活"),
        ("strict", "严格"),
        ("first_height", "首高 m"),
    ),
    "duel": (("win", "胜"), ("loss", "负"), ("serve_win", "发球胜"), ("receive_win", "接球胜")),
    "opening": (("first", "首球"), ("strict", "严格"), ("high", "合格次数"), ("survive", "存活")),
}
RATE = {"target", "down", "strict", "survive", "win", "loss", "serve_win", "receive_win", "first"}
SEVERITY = {"nominal": "标称", "breeze": "微风", "gust": "阵风", "storm": "强扰动"}


def val(x, metric):
    return f"{x:.2%}" if metric in RATE else f"{x:.3f}"


def spread(data, metric):
    a = 100 if metric in RATE else 1
    sd = data["sd"]
    y = f"{a * data['mean']:.3f}"
    return y if sd is None else y + f" ± {a * sd:.3f}"


def table(title, heads, rows):
    return [
        f"### {title}",
        "",
        "| " + " | ".join(heads) + " |",
        "|---|" + "---:|" * (len(heads) - 1),
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        "",
    ]


def rows(report, metric):
    for row in report["rows"]:
        if row["condition"] != "nominal":
            continue
        method = row["method"]
        seed = row["seed"]
        run = report["selection"][str(seed)].get(method)
        if not run:
            continue
        yield [
            method,
            seed,
            run["validation"]["step"],
            f"{run['seconds']:.2f}",
            *[val(row[k], k) for k, label in metric],
            f"{row['reward']:.3f}",
        ]


def result(source, reports, summary):
    lines = [
        "# VolleyBots 逐种子记录",
        "",
        "执行 `CF_DEVICE=cpu ./dani plot --source release --output outputs/charts` 可重建本表。"
        "每个训练种子独立选模，所有方法在同一测试初态集合上比较。",
        "",
        "## 主实验",
        "",
        "标称环境。秒数含该次训练、验证、选模及模型采集拟合。"
        "同一命令中后续种子可复用编译结果。公开分数是游戏回报，未按训练比例缩放。",
        "",
        "large 和 small 分别是 8,192 与 4,096 环境的多智能体 PPO。"
        "ma 是完整 MA-BPTT，cut 只切断预测交接状态的梯度，limited 是限制实仿初态量的 PPO。",
        "",
    ]
    for task, report in reports.items():
        metric = METRIC[task]
        heads = ["方法", "种子", "选中轮", "秒", *[label for _, label in metric], "回报"]
        lines += table(TASK[task], heads, rows(report, metric))
    lines += [
        "## 按环境比较",
        "",
        "统计量为训练种子均值 ± 样本标准差。目标命中和脚本胜率以百分数给出，合格穿越为每局次数。"
        "initial 是未训练高层，guide 关掉底层残差，transfer 把整局换成备选底层。",
        "",
    ]
    for task in TASK:
        k, title = METRIC[task][0]
        cases = summary[task]["scenarios"]
        names = list(cases["nominal"]["methods"])
        stats = []
        for m in names:
            values = [
                spread(case["methods"][m][k], k) if m in case["methods"] else "—"
                for case in cases.values()
            ]
            stats.append([m, *values])
        lines += table(TASK[task] + " · " + title, ["方法", *[SEVERITY[c] for c in cases]], stats)
    if "opening" in summary:
        data = read(source / "test/opening.json")
        lines += [
            "## 首拍专项",
            "",
            "每项只改变第一拍。original 为原策略，swap 只换底层，upper 只换首拍策略，"
            "opened 同时替换两者。另列首拍专项训练的轮次和秒数，共用原颠球权重和备选底层。",
            "",
        ]
        chosen = []
        for seed, r in data["selection"].items():
            d = evaluate.folder(source, "juggle", "opening", seed)
            cfg = read(d / "config.json")
            chosen.append([seed, r["validation"]["step"], f"{cfg['seconds']:.2f}"])
        lines += table("首拍 PPO", ["种子", "选中轮", "新增秒数"], chosen)
        for c in summary["opening"]["scenarios"]:
            metric = METRIC["opening"]
            values = [
                [
                    r["method"],
                    r["seed"],
                    *[val(r[k], k) for k, label in metric],
                    f"{r['reward']:.3f}",
                ]
                for r in data["rows"]
                if r["condition"] == c
            ]
            lines += table(
                "首拍 · " + SEVERITY[c],
                ["组合", "种子", *[label for _, label in metric], "回报"],
                values,
            )
    lines += [
        "## 配对差",
        "",
        "标称与阵风环境。每个种子先算左项减右项，再求均值 ± 样本标准差。"
        "首拍专项比较整场严格成功率。比例差的单位为百分点，其余为每局次数。"
        "正、负和零表示该差值在多少个训练种子上大于、小于或等于零。",
        "",
    ]
    tasks = {**TASK, "opening": "首拍"}
    for case in ("nominal", "gust"):
        values = []
        for task, name in tasks.items():
            if task not in summary:
                continue
            k = "strict" if task == "opening" else METRIC[task][0][0]
            for pair, results in summary[task]["scenarios"][case]["paired"].items():
                a = results[k]
                total = len(reports["juggle" if task == "opening" else task]["selection"])
                values.append(
                    [
                        name,
                        pair.replace("_minus_", " − "),
                        spread(a, k),
                        a["higher"],
                        a["lower"],
                        total - a["higher"] - a["lower"],
                    ]
                )
        lines += table(SEVERITY[case], ["场景", "差值方向", "差", "正", "负", "零"], values)
    lines += [
        "## 模型诊断",
        "",
        "每种子分别拟合世界模型。留出误差按预测位置的坐标分量算均方根，"
        "闭环偏差为当前策略的预测回报减实仿回报，闭环 MAE 为逐局绝对差的均值。",
        "",
    ]
    checks = []
    for name, key in (("ma", "models"), ("cut", "cut_models")):
        for seed, check in reports["attack"].get(key, {}).items():
            d = evaluate.folder(source, "attack", name, seed)
            fit = read(d / "model.json")
            checks.append(
                [
                    name,
                    seed,
                    f"{fit['collect_seconds']:.2f}",
                    f"{fit['fit_seconds']:.2f}",
                    f"{fit['body_m']:.4f}",
                    f"{fit['intercept_m']:.4f}",
                    f"{check['closed_reward_bias']:.3f}",
                    f"{check['closed_reward_mae']:.3f}",
                ]
            )
    lines += table(
        "训练留出集和选中策略的闭环检查",
        ["方法", "种子", "采集秒", "拟合秒", "机体 m", "截球点 m", "闭环偏差", "闭环 MAE"],
        checks,
    )
    return "\n".join(lines)
