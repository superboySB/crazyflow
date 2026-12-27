"""Pool explicitly matched trials and emit auditable FlightBench tables."""

import json
from pathlib import Path

import numpy as np

from . import maps
from .explore import LABELS

PPO = ("route", "small", "robust", "depth", "transfer", "vision_rl", "imu_rl")
IL = ("vision", "imu")
NAMES = (
    "fixed3",
    "fixed5",
    "bend",
    "fast",
    "mpc",
    "route",
    "small",
    "depth",
    "robust",
    "transfer",
    "bc_vision",
    "vision",
    "vision_rl",
    "bc_imu",
    "imu",
    "imu_rl",
)
PAIRS = (
    ("robust", "route"),
    ("route", "small"),
    ("depth", "route"),
    ("transfer", "robust"),
    ("vision", "bc_vision"),
    ("imu", "bc_imu"),
    ("vision", "imu"),
    ("vision_rl", "vision"),
    ("imu_rl", "imu"),
    ("vision_rl", "imu_rl"),
)


def load(path):
    return json.loads(Path(path).read_text())


def section(title, head, rows):
    header = " | ".join(head)
    sep = " | ".join(["---"] + ["---:"] * (len(head) - 1))
    return [f"## {title}", "", header, sep, *(" | ".join(str(x) for x in row) for row in rows), ""]


def moment(x):
    valid = x[np.isfinite(x)]
    return f"{valid.mean():.3f} ± {valid.std():.3f}" if len(valid) else "—"


def pct(x):
    return f"{100 * np.mean(x):.2f}"


class Results:
    def __init__(self, root, scores, stress):
        self.root = root
        self.test = load(scores / "scores.json")
        self.scale = load(root / "scale.json")
        self.wind = load(stress / "stress.json")
        self.levels = np.asarray(self.wind["levels"])
        self.seeds = self.test["seeds"]
        self.difficulty = load(root / "difficulty.json")
        self.rows = {}
        head = 0
        for name, n in self.test["counts"].items():
            self.rows[name] = slice(head, head + n)
            head += n
        self.groups = {}
        self.holdout = np.array([2, 4, 5, 7])
        self.data = {}
        self.latency = {}
        with np.load(scores / "outcomes.npz", allow_pickle=False) as a:
            fields = [k.split("__")[1] for k in a.files if k.startswith("route_11__")]
            for key in NAMES:
                tags = [key] if key in self.test["results"] else [f"{key}_{s}" for s in self.seeds]
                self.groups[key] = tags
                self.data[key] = {k: np.stack([a[f"{t}__{k}"] for t in tags]) for k in fields}
                self.latency[key] = np.median([self.test["policy"][t]["median_ms"] for t in tags])
        self.history = {
            key: [load(root / key / str(seed) / "selection.json") for seed in self.seeds]
            for key in (*PPO, *IL)
        }

    def get(self, key, field="success", group="gust"):
        return self.data[key][field][:, self.rows[group]]

    def severe(self, key):
        return np.array([self.wind["results"][tag]["success"] for tag in self.groups[key]])

    def rate(self, key, group):
        return pct(self.get(key, group=group))

    def overview(self, key):
        return [
            LABELS[key],
            *[self.rate(key, g) for g in self.rows],
            pct(self.get(key, "benchmark")),
            f"{self.latency[key]:.3f}",
            *[moment(self.get(key, k)) for k in ("speed", "curvature", "acc", "jerk")],
        ]

    def pair(self, a, b, group):
        x, y = (self.get(k, group=group) for k in (a, b))
        delta = (x.astype(float) - y).mean(axis=(1, 2))
        return [
            LABELS[a] + " / " + LABELS[b],
            group,
            (x & y).sum(),
            (x & ~y).sum(),
            (~x & y).sum(),
            (~x & ~y).sum(),
            " / ".join(f"{100 * d:+.2f}" for d in delta),
        ]

    def failures(self, key):
        def get(field):
            return self.get(key, field, "storm")

        ok = get("success")
        hit, out = get("hit"), get("bounds")
        lost = ~(ok | hit | out)
        return [
            LABELS[key],
            ok.size,
            ok.sum(),
            hit.sum(),
            out.sum(),
            lost.sum(),
            (get("benchmark") & ~ok).sum(),
            (ok & ~get("benchmark")).sum(),
            " / ".join(pct(s) for s in ok),
        ]

    def timings(self, key, seed, selection):
        config = load(self.root / key / str(seed) / "config.json")
        best = selection["best"]
        n = config["envs"]
        samples = n * config.get("chunks", 1) * config["horizon"] * config["iterations"]
        elapsed = selection["elapsed_s"] if key in PPO else selection["history"][-1]["elapsed_s"]
        return [
            LABELS[key],
            seed,
            n,
            samples,
            round(elapsed, 2),
            best["step"],
            pct(best["success"]),
            f"{best['quality']:.4f}",
            selection["bc"]["step"] if key in IL else "—",
        ]

    def write(self, path):
        lines = [
            "# FlightBench 逐项结果",
            "",
            "下表由逐架次记录计算。除注明外，成功率以百分数表示。"
            "固定算法只运行一份，学习算法合并训练种子 11、29、47。"
            "每个种子每条航线按标称 1、起飞偏差 10、阵风 64、强扰动 64 架次评测。",
            "",
            "逐门要求按照航点顺序进入 0.4 m 球。终点判定只需飞离起点后进入 1.5 m 球。"
            "速度、曲率、加速度与加加速度积分仅统计通过终点判定的记录，给出均值 ± 总体标准差。"
            "加速度与加加速度为平方时间积分除以轨迹长度，单位分别为 m/s³ 与 m/s⁵。"
            "在线耗时为 CPU 单架次 5 次预热后 100 次同步调用的中位数，跨种子再取中位数。"
            "它含 JAX 分派、观测计算与控制命令生成，不含仿真积分、建图、离线规划和图形渲染。",
            "",
        ]
        lines += section(
            "总体结果",
            [
                "方法",
                "标称",
                "起飞",
                "阵风",
                "强扰动",
                "阵风终点",
                "在线 ms",
                "阵风 m/s",
                "曲率 1/m",
                "加速度积分",
                "加加速度积分",
            ],
            [self.overview(k) for k in NAMES],
        )
        lines += section(
            "强扰动下的失败原因",
            [
                "方法",
                "架次",
                "逐门",
                "触碰",
                "越界",
                "超时",
                "仅终点",
                "仅逐门",
                "各训练种子逐门 %",
            ],
            [self.failures(k) for k in NAMES],
        )
        lines.extend(
            [
                "同局配对按训练种子、航线和扰动样本编号对齐。"
                "差值为左侧减右侧的成功率百分点。样本在模型之间共享，"
                "种子也并非独立测试地图，因此只做描述性比较。",
                "",
            ]
        )
        lines += section(
            "同局配对",
            ["左 / 右", "工况", "双赢", "仅左", "仅右", "双败", "各种子差值"],
            [self.pair(a, b, g) for a, b in PAIRS for g in ("gust", "storm")],
        )
        lines += section(
            "留出航线 2、4、5、7",
            ["方法", "工况", "训练航线逐门", "留出航线逐门", "留出航线速度 m/s"],
            [
                [
                    LABELS[k],
                    g,
                    pct(self.get(k, group=g)[:, :, [0, 1, 3, 6]]),
                    pct(self.get(k, group=g)[:, :, self.holdout]),
                    moment(self.get(k, "speed", g)[:, :, self.holdout]),
                ]
                for k in ("robust", "transfer")
                for g in ("gust", "storm")
            ],
        )
        lines += section(
            "独立风力扫描",
            ["方法", *[f"{x:g}×" for x in self.levels]],
            [
                [LABELS[k], *[pct(v) for v in self.severe(k).T]]
                for k in NAMES
                if self.groups[k][0] in self.wind["results"]
            ],
        )
        lines += section(
            "全部训练与选择",
            [
                "方法",
                "种子",
                "并行",
                "决策数",
                "秒",
                "最佳步",
                "验证逐门",
                "验证分数",
                "最佳 BC 步",
            ],
            [
                self.timings(k, s, run)
                for k, rows in self.history.items()
                for s, run in zip(self.seeds, rows, strict=True)
            ],
        )
        lines.extend(
            [
                "秒数含各次训练更新、验证和当次即时编译，不含容器启动、读图与初始化。"
                "同一命令内后两个种子会复用已编译的函数。"
                "残差 PPO 的时间和决策数仅计增量，全流程需加上鲁棒 PPO 教师及相应 DAgger 学生。",
                "",
            ]
        )
        lines += section(
            "单次 PPO 更新的并行吞吐",
            ["世界数", "样本", "中位 ms", "决策每秒", "物理步每秒"],
            [
                [
                    r["worlds"],
                    r["batch"],
                    round(r["median_s"] * 1000, 2),
                    round(r["decisions_s"]),
                    round(r["hz500_steps_s"]),
                ]
                for r in self.scale["results"]
            ],
        )
        lines += section(
            "离线 B 样条规划",
            ["航线", "拟合 ms", "初始代价", "结束代价", "最大 m/s", "最大 m/s²", "最小参考点距 m"],
            [
                [
                    k,
                    *[
                        round(v[x], 4)
                        for x in (
                            "fit_ms",
                            "start_cost",
                            "cost",
                            "max_speed",
                            "max_acceleration",
                            "reference_gap",
                        )
                    ],
                ]
                for k, v in self.test["fast"].items()
            ],
        )
        lines.extend([f"八航线的 MPC 预计算总耗时 {self.test['mpc_prepare_s']:.3f} 秒。", ""])
        for i, name in enumerate(maps.NAMES):
            d = self.difficulty[name]
            title = f"{i} · {name}　TO {d['TO']:.3f}　VO {d['VO']:.3f}　AOL {d['AOL']:.5f}"
            lines += section(
                title,
                [
                    "方法",
                    "起飞",
                    "阵风",
                    "强扰动",
                    "阵风终点",
                    "阵风 m/s",
                    "曲率 1/m",
                    "加速度积分",
                    "加加速度积分",
                ],
                [
                    [
                        LABELS[k],
                        *[pct(self.get(k, group=g)[:, :, i]) for g in ("launch", "gust", "storm")],
                        pct(self.get(k, "benchmark")[:, :, i]),
                        *[
                            moment(self.get(k, f)[:, :, i])
                            for f in ("speed", "curvature", "acc", "jerk")
                        ],
                    ]
                    for k in NAMES
                ],
            )
        path.write_text("\n".join(lines))
