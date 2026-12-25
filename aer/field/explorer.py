"""Build an offline, paired flight explorer from the complete ScaleNav evaluation."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np
import shapely as sh
from scale_nav.data import load_benchmark, prepare_task, verify_file
from scale_nav.navmesh import NavMesh

from aer.field.scores import summarize

PAIRS = (("jepa", "bc"), ("tinyj", "tinyb"))
SEEDS = range(3)


def _cm(points: np.ndarray) -> list[int]:
    """Flatten centimetre coordinates. Preserve every pose including repeated positions."""
    return np.rint(np.asarray(points) * 100).astype(int).ravel().tolist()


# Quantize only the exported display, retaining 1 mm/s and 0.01° resolution.
STATE_SCALE = [100, 100, 100, 10000] * 2 + [1000] * 6 + [10] * 3 + [1] * 4


def _series(row: dict, telemetry: list) -> list:
    """Keep state, executed actions and STOP evaluations on their distinct clocks."""
    state = np.asarray(telemetry, dtype=float)
    if state.shape != (len(row["poses"]), 21) or not np.isfinite(state).all():
        raise ValueError(f"Bad telemetry for {row['case_id']} {row['policy']}")
    np.testing.assert_allclose(state[:, 8:11], np.asarray(row["poses"])[:, :3], atol=0.0005, rtol=0)
    controls = []
    for cmd in row["commands"]:
        # Store body displacement in mm and clockwise yaw in hundredths of a degree.
        values = []
        for key in ("issued_action3", "model_action3", "realized_delta3", "base"):
            if key in cmd:
                fwd, right, cw = cmd[key]
                values.extend((round(fwd * 1000), round(right * 1000), round(np.degrees(cw) * 100)))
        if "waypoint" in cmd:
            values.extend(round(v * 1000) for v in (*cmd["waypoint"], *cmd["tof_min_m"]))
        controls.append([int(cmd["clipped"]), *values])
    timing = np.asarray(row["timing_ms"]["render_policy_execute"])
    if timing.shape != (len(row["stop_probabilities"]), 3) or not np.isfinite(timing).all():
        raise ValueError("Invalid policy timing")
    return [
        np.rint(state * STATE_SCALE).astype(int).tolist(),
        controls,
        [round(p * 10000) for p in row["stop_probabilities"]],
        np.rint(timing * 100).astype(int).tolist(),
    ]


def _flight(path: Path, samples: dict, channels: list) -> list:
    row = json.loads(path.read_bytes())
    channels.append(_series(row, samples[path.stem]))
    metric = row["metrics"]["semantic"]
    gap = metric[
        "point_distance_m" if metric["target_mode"] == "doorway" else "robot_footprint_distance_m"
    ]
    result = {
        "collision": "C",
        "max_steps": "T",
        "model_stop": "S" if row["metrics"]["success"] else "F",
    }
    return [
        result[row["termination"]],
        round(row["path_length_m"], 3),
        round(gap, 3),
        round(row["elapsed_s"], 3),
        _cm(np.asarray(row["poses"])[:, :2]),
    ]


def _collect(nav: Path, root: Path) -> dict:
    """Audit all logs before packing only geometry, instructions and paired traces."""
    base = nav / "data/interior"
    benchmark = load_benchmark(nav / "refs/ScaleNav")
    difficulty = json.loads((root / "difficulty.json").read_bytes())
    strict = set(difficulty["strict"])
    rooms, cases, channels = {}, [], []
    hover = None
    expected = {prefix + str(s) for pair in PAIRS for prefix in pair for s in SEEDS}
    for dataset in ("blocked", "standard"):
        folder = root / dataset
        telemetry = json.loads((root / "telemetry" / (dataset + ".json")).read_bytes())
        if hover is None:
            hover = telemetry["hover"]
        if not np.isclose(hover, telemetry["hover"]) or hover <= 0:
            raise ValueError("Unmatched hover thrust")
        samples = telemetry["rows"]
        summary = summarize(folder)
        if set(summary["bindings"]) != expected:
            raise ValueError(f"{folder} needs both models, JEPA and BC, and all three seeds")
        panel = json.loads((folder / "panel.json").read_bytes())
        if dataset == "blocked":
            gaps = difficulty["lower_bound_m"]
            if (
                panel["cases"] != difficulty["cases"]
                or set(gaps) != set(panel["tasks"])
                or strict != {k for k, v in gaps.items() if v > 0.001}
            ):
                raise ValueError("Mismatched geometry audit")
        elif panel["cases"] != "benchmark" or set(panel["tasks"]) != {
            t["scene_id"] + "-" + t["episode_id"] for t in benchmark["episodes"]
        }:
            raise ValueError("Incomplete standard benchmark")

        for key, task in sorted(panel["tasks"].items()):
            scene = task["scene_id"]
            labels = base / "labels" / f"{scene}.json"
            if scene not in rooms:
                mesh = base / "navmeshes" / f"{scene}.navmesh"
                assets = benchmark["assets"][scene]
                verify_file(mesh, assets["navmesh"])
                if labels.exists():
                    verify_file(labels, assets["labels.json"])
                # Store each room once. The simplification never participates in scoring.
                area = sh.simplify(NavMesh(mesh).area, 0.01, preserve_topology=True)
                rooms[scene] = [
                    _cm(np.asarray(ring.coords) * [1, -1])
                    for polygon in sh.get_parts(area)
                    for ring in (polygon.exterior, *polygon.interiors)
                ]
            contract = prepare_task(task, labels)["target_contract"]
            footprint = contract.get("semantic_target_footprint_world_xz")
            cases.append(
                dict(
                    key=key,
                    offset=len(channels),
                    ref=scene + "-" + task["source_episode"],
                    room=scene,
                    set=dataset,
                    strict=key in strict,
                    label=task["target_label"],
                    text=task["instruction"],
                    goal=_cm(np.asarray(task["goal_xyz"])[[0, 2]] * [1, -1]),
                    target=_cm(np.asarray(footprint) * [1, -1]) if footprint else [],
                    mismatch=key in summary["initial_rgb_mismatches"],
                    models=[
                        [
                            [
                                _flight(folder / f"{key}__{prefix}{s}.json", samples, channels)
                                for prefix in pair
                            ]
                            for s in SEEDS
                        ]
                        for pair in PAIRS
                    ],
                )
            )
        print(dataset, len(panel["tasks"]), "starts verified", flush=True)
    # Compress instruments separately: the maps remain usable during decoding.
    raw = json.dumps(channels, separators=(",", ":"), allow_nan=False).encode()
    archive = base64.b64encode(gzip.compress(raw, compresslevel=5, mtime=0)).decode()
    return dict(rooms=rooms, cases=cases, hover=hover, scale=STATE_SCALE, archive=archive)


def build(nav: Path, root: Path, out: Path) -> None:
    """Write one UTF-8 document. No service endpoints, raw logs or absolute paths."""
    data = json.dumps(
        _collect(nav, root), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("__DATA__", data.replace("<", r"\u003c")), encoding="utf-8")
    print(out, out.stat().st_size, "bytes")


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline';
  style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>飞行对照 · ScaleNav</title>
<style>
*{box-sizing:border-box}
:root{--bg:#eef2f5;--ink:#10263b;--dim:#53687a;--line:#dce4eb;--a:#06766f;--b:#b74823}
body{margin:0;
  background:var(--bg);
  color:var(--ink);
  font:14px/1.5 system-ui,"DejaVu Sans","PingFang SC","Microsoft YaHei",sans-serif;
  font-variant-numeric:tabular-nums}
main{max-width:1510px;margin:auto;padding:20px 28px 24px}
header,.line,.btns,.legend,.entry,.metrics,.info{display:flex;align-items:center;gap:10px}
header,.line{justify-content:space-between}
header{margin-bottom:16px}
h1,h2,p{margin:0}
h1{font-size:25px;letter-spacing:1px}h2{font-size:20px;line-height:1.4}
small,.sub,.legend,footer{font-size:13px;color:var(--dim)}
small{font-weight:500}b,strong,h1,h2{font-weight:690}
.tag{font:700 12px system-ui,sans-serif;letter-spacing:1.4px;color:var(--a)}
.card{background:white;
  border:1px solid var(--line);
  border-radius:14px;
  box-shadow:0 2px 3px #12354504}
.filters{display:grid;
  grid-template-columns:1.1fr 1.1fr 1fr .9fr 1fr auto;
  align-items:end;
  gap:12px;
  padding:14px 18px}
label{display:block;font-size:12px;color:var(--dim);font-weight:650;min-width:0}
select,button,input{min-width:0;
  cursor:pointer;
  color:var(--ink);
  background:#f7fafb;
  border:1px solid #cfdae3;
  border-radius:8px;
  font:inherit;
  padding:7px 10px;
  height:38px}
select{margin-top:4px;width:100%;font-size:14px}
input{width:100%;cursor:text}
button:hover,select:hover{background:#e9f4f4;border-color:#88b5bd}
button:disabled{opacity:.4;cursor:default}
button[aria-pressed=true]{color:white;background:#1c4254;border-color:#1c4254}
:focus-visible{outline:3px solid #3dabb8;outline-offset:1px}
.summary{display:grid;grid-template-columns:1.2fr 1fr 1fr 1fr 1.6fr;gap:12px;margin:12px 0}
.summary>div{padding:12px 18px}
.summary strong{display:block;font-size:26px;line-height:1.4}
.a{color:var(--a)}.b{color:var(--b)}
#bar{display:flex;height:11px;border-radius:5px;overflow:hidden;margin:9px 0 5px}
#counts{font-size:12px}
.layout{display:grid;grid-template-columns:279px minmax(0,1fr);gap:14px}
aside{padding:14px;display:flex;flex-direction:column;gap:9px;min-height:0}
#list{overflow:auto;height:0;flex:1;min-height:290px;scrollbar-width:thin}
.entry{gap:6px;padding:7px 4px;border-top:1px solid #e8edf0}
.entry.active{background:#edf4f7}
.entry>span{flex:1;
  min-width:0;
  font-size:13px;
  overflow:hidden;
  text-overflow:ellipsis;
  white-space:nowrap}
.cell{width:30px;
  height:31px;
  font-size:13px;
  padding:0;
  font-weight:bold;
  border:0;
  border-radius:6px}
.cell.active{box-shadow:0 0 0 2px #163144,0 0 0 4px white}
.cell:disabled{opacity:.2;box-shadow:none}
.j{background:#d0f3ec;color:#01695d}.bwin{background:#ffe1d1;color:#9a3d19}
.both{background:#dce8ff;color:#224d97}.none{background:#e3e7ec;color:#46596a}
.detail{padding:18px;min-width:0}
#viewer>.line{align-items:flex-start;flex-wrap:wrap}
#viewer>.line>div:first-child{min-width:0;max-width:100%}
#key{overflow-wrap:anywhere;font:12px/1.6 ui-monospace,monospace;color:var(--dim)}
#instruction{margin:9px 0 14px;font-size:18px;font-weight:540}
#flags{font-size:12px;color:#935319}
.btns{gap:6px;flex-wrap:wrap}.btns button{height:34px;font-size:13px}
#metrics,#maps{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
#maps.overlay{grid-template-columns:1fr}
.metrics{justify-content:space-between;
  gap:5px;
  flex-wrap:wrap;
  padding:9px 0 4px;
  border-top:1px solid var(--line)}
.metrics b{font-size:17px}.metrics strong{font-size:14px}
.info{padding-bottom:7px;font-size:13px;gap:6px 16px;flex-wrap:wrap;color:var(--dim)}
.info span{white-space:nowrap}
canvas{width:100%;
  height:clamp(250px,23vw,375px);
  border-radius:10px;
  display:block;
  background:#12283b}
.overlay canvas{height:clamp(330px,31vw,510px)}
.legend{flex-wrap:wrap;gap:5px 15px;margin:10px 0}
.legend b{margin-right:4px}.legend .a,.legend .b{font-size:16px}
#scrub{display:flex;gap:10px;align-items:center}
#scrub input{flex:1;accent-color:var(--a);cursor:pointer;padding:0;height:18px}
#time{min-width:90px;text-align:right}
#empty{text-align:center;padding:90px 5px}
footer{margin-top:13px;line-height:1.8}footer details{margin-top:6px}summary{cursor:pointer}
[hidden]{display:none!important}
@media(max-width:1100px){main{padding:14px}
  .layout{grid-template-columns:minmax(0,1fr)}
  aside{order:2}
  #list{height:260px;
  flex:none;
  min-height:0}
.summary>div{padding:10px}
  .filters{grid-template-columns:repeat(3,minmax(0,1fr))}
  .entry{gap:10px}}
@media(max-width:680px){main{padding:10px}
  .summary{grid-template-columns:repeat(2,minmax(0,1fr));
  gap:7px}
.summary>div:last-child{grid-column:span 2}
  .summary strong{font-size:23px}
  .filters{grid-template-columns:1fr 1fr;
  padding:11px;
  gap:8px}
#viewer>.line>div:first-child{width:100%}
.detail{padding:12px}#instruction{font-size:16px}#metrics,#maps{gap:6px}.metrics{display:block}
.metrics strong{display:block;
  font-size:13px}
  .metrics b{font-size:14px}
  .info{display:grid;
  font-size:12px;
  gap:2px}
canvas{height:195px}.overlay canvas{height:280px}
#total{max-width:132px;text-align:right}h1{font-size:22px}.tag{font-size:10px}.line{gap:6px}}
#instruments,#readouts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
#instruments{margin:12px 0 8px}
.pod{background:#102638;border-radius:12px;padding:13px;color:#eaf5fa;min-width:0}
.pod:nth-child(1){--accent:#53e7cb}.pod:nth-child(2){--accent:#ffa07d}
.pod b{color:var(--accent)}
.pod .line{gap:5px;flex-wrap:wrap;font-size:13px}
.pod small,.pod .quiet{color:#bad1dd;font-size:12px}
.pod canvas{aspect-ratio:3.5;height:auto;background:transparent;display:block}
.axes{display:grid;grid-template-columns:repeat(3,1fr);text-align:center;gap:3px}
.axes small{display:block;font-size:12px}
.axes b{display:block;font-size:13px}
.rpy{width:100%;border-collapse:collapse;text-align:right;font-size:13px}
.rpy td,.rpy th{padding:4px 1px}
.rpy th{font-weight:500;color:#bcd1dc}
.rpy td:first-child,.rpy th:first-child{text-align:left}
.rpy tr:first-child{border-bottom:1px solid #375268}
.rpy tr:last-child{color:white;font-weight:650}
.rpy tr:nth-child(2){color:var(--accent)}
.live{margin:9px 0;padding:7px 0;border-block:1px solid #355366}
.actions{font-size:13px;line-height:1.85}
.stopline{height:4px;border-radius:4px;position:relative;background:#304d60;margin-top:8px}
.stopline:after{content:"";position:absolute;width:2px;background:#f3e7c4;
  left:50%;top:-2px;bottom:-2px}
.stopline div{height:100%;background:var(--accent);border-radius:4px}
#advanced{margin-top:8px;padding:9px 12px;background:#f3f7f9;border-radius:9px}
#advanced summary{font-weight:620}
#readouts{margin-top:8px}
#readouts>div{min-width:0}
#readouts .line{border-bottom:1px solid #dce5ea;font-size:13px;
  padding:5px 0;flex-wrap:wrap;gap:3px}
#readouts span{color:var(--dim)}
#readouts b{text-align:right;overflow-wrap:anywhere;font-weight:560}
#rule{margin-top:9px}
#scrub select{width:auto;font-size:13px;margin:0;padding:3px 5px}
@media(max-width:760px){
  #instruments,#readouts{grid-template-columns:minmax(0,1fr);gap:9px}
  #scrub{gap:6px;flex-wrap:wrap}
  #scrub input{min-width:50px}
  #time{min-width:0;font-size:12px}
  #scrub button{padding:6px}
}
</style></head>
<body><main>
<header>
  <div>
  <div class="tag">SCALENAV　/　CRAZYFLOW　+　3DGS</div><h1>飞行对照</h1></div>
  <div class="sub" id="total"></div></header>
<div class="filters card">
<label>起点范围<select id="dataset">
  <option value="blocked">受阻起点</option>
  <option value="strict">严格受阻子集</option>
  <option value="standard">原版起点</option></select></label>
<label>模型组合<select id="model">
  <option value="0">航点 + 四向 ToF</option>
  <option value="1">Tiny 直接动作</option></select></label>
<label>房间<select id="room"></select></label>
<label>训练种子<select id="seed">
  <option value="">全部种子</option>
  <option>0</option>
  <option>1</option>
  <option>2</option></select></label>
<label>浏览结果<select id="result">
  <option value="all">全部结果</option>
  <option value="j">仅 JEPA 成功</option>
  <option value="bwin">仅 BC 成功</option>
  <option value="both">双方成功</option>
  <option value="none">双方失败</option>
  <option value="jf">JEPA 失败</option>
  <option value="bf">BC 失败</option>
  <option value="C">有碰撞</option>
  <option value="F">有误停</option>
  <option value="T">有超时</option></select></label>
<button id="reset">重置</button></div>
<div class="summary">
<div class="card">
  <small>统计范围</small>
  <strong id="pairs"></strong>
  <small id="scope"></small></div>
<div class="card">
  <small>JEPA 成功率</small>
  <strong id="js" class="a"></strong>
  <small id="jc"></small></div>
<div class="card">
  <small>BC 成功率</small>
  <strong id="bs" class="b"></strong>
  <small id="bc"></small></div>
<div class="card">
  <small>成功率差值</small>
  <strong id="gap"></strong>
  <small>JEPA − BC · 百分点</small></div>
<div class="card"><small>配对结果分布</small><div id="bar"></div><div id="counts"></div></div>
</div>
<div class="layout">
<aside class="card">
<div class="line"><b>选择起点</b><small id="shown"></small></div>
<input id="search" type="search" aria-label="搜索起点" placeholder="搜索指令、目标或编号">
<small>每行从左至右为训练种子 0 / 1 / 2</small>
<div id="list"></div>
<div class="legend">
  <span><b class="a">J</b>仅 JEPA</span>
  <span><b class="b">B</b>仅 BC</span>
  <span>✓ 双方成功</span>
  <span>× 双方失败</span></div>
</aside>
<div class="detail card">
<div id="empty" hidden>没有匹配的飞行，请调整浏览结果或清空搜索框。</div>
<section id="viewer">
<div class="line"><div><h2 id="heading"></h2><div id="key"></div></div>
<div class="btns">
  <button id="other" title="切换同一任务的起点并清空结果与搜索过滤"></button>
  <small id="ordinal"></small>
  <button id="prev">← 上一对</button>
  <button id="next">下一对 →</button>
  <button id="overlay" aria-pressed="false">叠图</button></div></div>
<div id="flags"></div>
<p id="instruction" lang="en"></p>
<div id="metrics"></div>
<div id="maps">
  <canvas id="left" aria-label="JEPA 轨迹图"></canvas>
  <canvas id="right" aria-label="BC 轨迹图"></canvas></div>
<div class="legend">
  <span class="a">━ JEPA</span>
  <span class="b">━ BC</span>
  <span>○ 起点</span>
  <span>● 终点</span>
  <span>✕ 碰撞</span>
  <span style="color:#87550b">◆ 导航点</span>
  <span>金色区域为目标轮廓</span>
  <span>虚线为起点到导航点连线</span></div>
<div id="scrub">
  <button id="play">回放</button>
  <input id="slider" aria-label="回放时刻" type="range" value="0" min="0" max="1"
  step="any" title="按 ← / → 逐拍查看，包含两侧终止时刻">
  <select id="speed" aria-label="回放倍速">
    <option value=".25">¼×</option><option value=".5">½×</option>
    <option value="1" selected>1×</option><option value="2">2×</option></select>
  <output id="time"></output></div>
<div id="instruments" aria-label="同步飞行仪表"></div>
<div class="sub" id="scaleNote">正在解码机载数据…</div>
<details id="advanced"><summary>指令、机体状态与电机明细</summary>
<div id="readouts"></div>
<div class="sub">策略每 0.25 秒发出机体前移、右移和顺时针转角，飞控将它转换为姿态设定。
摇杆反映控制设定，超过显示量程时停在边界。地平仪显示实际姿态。
正横滚向右、正俯仰前倾，偏航角和机体 Z 轴角速度逆时针为正。
末帧状态停在终点，控制量保留末次执行值。主动停机时 STOP 取最终决策，碰撞与超时取末次决策。
</div></details>
<div class="sub" id="rule"></div>
</section>
</div></div>
<footer>
<b>如何读图</b>　按起点和训练种子配对。
上方统计保留所选起点范围、模型、房间和种子内的全部记录，浏览结果与搜索只改变列表。
地图和标注仅用于复盘。
<details><summary>几何定义与限制</summary>
受阻起点到指定导航点的直线穿过不可通行区域。
严格受阻是其中的子集，即沿该线在首次受阻前，即使放宽机体朝向也无法达到停机阈值。
其他直线仍有可能抵达同一目标。
<br>
轨迹取自控制周期记录的水平位置，每 0.25 秒一个样本，另保留碰撞终点。
各图同尺度，右为 +X，上为 +Y。
位置取整到厘米，导航网格简化约 1 厘米。
成绩和接触结果直接读取评测日志。
不同种子共享任务，不能视为独立房间。
</details></footer>
</main>
<script type="application/json" id="records">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const bundle=JSON.parse($("records").textContent);
const {rooms,cases,hover,scale} = bundle;
$("records").remove();
const sets = () => cases.filter(c =>
  $("dataset").value==="strict" ? c.strict : c.set===$("dataset").value);
const labels = {S:"成功",C:"碰撞",F:"误停",T:"超时"};
const kinds = ["both","j","bwin","none"], icons=["✓","J","B","×"];
const names = ["双方成功","仅 JEPA","仅 BC","双方失败"];
const colors = ["#648add","#098679","#da7146","#93a3b4"];
const values = (task,s) => task.models[+$("model").value][s];
const kind = ([a,b]) => (a[0]==="S"?0:2)+(b[0]==="S"?0:1);
const pct = n => (n*100).toFixed(1)+"%";
let rows=[],index=0,chosen=null,overlay=false,until=0,clock=0;
function part(tag,text,cls){
  const el = document.createElement(tag);
  el.textContent=text;
  if(cls) el.className=cls;
  return el;
}
function updateRooms(){
  const current=$("room").value;
  const list=[...new Set(sets().map(c=>c.room))].sort();
  $("room").replaceChildren(new Option("全部房间",""),...list.map(r=>new Option(r,r)));
  if(list.includes(current)) $("room").value=current;
}
function update(){
  const result=$("result").value, search=$("search").value.toLowerCase().trim();
  const tasks=sets().filter(c=>!$("room").value||c.room===$("room").value);
  const counts=[0,0,0,0],hits=[0,0];
  const fragment=document.createDocumentFragment();
  rows=[];
  for(const task of tasks){
    const entry=part("div","","entry"),caption=part("span",task.label+" · "+task.room);
    caption.title=task.key+" · "+task.text;
    entry.append(caption);
    const match=(task.key+" "+task.label+" "+task.text).toLowerCase().includes(search);
    let show=false;
    for(let seed=0;seed<3;seed++){
      const pair=values(task,seed),k=kind(pair);
      const valid=$("seed").value===""||seed===+$("seed").value;
      if(valid){
        counts[k]++;
        pair.forEach((f,i)=>{if(f[0]==="C")hits[i]++});
      }
      const ok=result==="all"||result===kinds[k]||result==="jf"&&pair[0][0]!=="S"||
        result==="bf"&&pair[1][0]!=="S"||pair.some(f=>f[0]===result);
      const cell=part("button",icons[k],"cell "+kinds[k]);
      cell.disabled=!(match&&valid&&ok);
      cell.title=task.label+" · 种子 "+seed+" · "+names[k];
      cell.setAttribute("aria-label",cell.title);
      if(!cell.disabled){
        show=true;
        const i=rows.length;
        cell.onclick=()=>select(i);
        rows.push({task,seed,pair,cell,entry});
      }
      entry.append(cell);
    }
    if(show)fragment.append(entry);
  }
  $("list").replaceChildren(fragment);
  const n=counts.reduce((a,b)=>a+b,0),a=counts[0]+counts[1],b=counts[0]+counts[2];
  $("pairs").textContent=n+" 对";
  $("scope").textContent=tasks.length+" 个起点 · "+new Set(tasks.map(c=>c.room)).size+" 间";
  $("js").textContent=pct(a/n);
  $("bs").textContent=pct(b/n);
  $("jc").textContent=a+" / "+n+" · 碰撞 "+hits[0];
  $("bc").textContent=b+" / "+n+" · 碰撞 "+hits[1];
  $("gap").textContent=(a>b?"+":"")+((a-b)*100/n).toFixed(1);
  $("bar").replaceChildren(...counts.map((v,i)=>{
    const band=part("span","");band.style.background=colors[i];band.style.flex=v;
    band.title=names[i]+" "+v;return band;
  }));
  $("counts").textContent=counts.map((v,i)=>icons[i]+" "+v).join("　");
  $("shown").textContent="匹配 "+rows.length+" 对";
  $("empty").hidden=!!rows.length;
  $("viewer").hidden=!rows.length;
  const found=rows.findIndex(r=>r.task.ref===chosen?.task.ref&&r.seed===chosen.seed);
  const same=rows.findIndex(r=>r.task.ref===chosen?.task.ref);
  select(found>=0?found:Math.max(0,same));
}
function select(i){
  pause();
  if(chosen){
    chosen.cell.classList.remove("active");
    chosen.entry.classList.remove("active");
  }
  index=i;chosen=rows[index];
  if(!chosen)return;
  const {task,seed,pair,cell,entry}=chosen;
  cell.classList.add("active");entry.classList.add("active");
  const list=$("list"),a=list.getBoundingClientRect(),b=entry.getBoundingClientRect();
  if(b.top<a.top||b.bottom>a.bottom) list.scrollTop+=b.top-a.top-list.clientHeight/2+20;
  $("ordinal").textContent=(index+1)+" / "+rows.length;
  $("prev").disabled=!index;$("next").disabled=index===rows.length-1;
  $("heading").textContent=task.label+"　·　种子 "+seed+"　·　"+names[kind(pair)];
  $("key").textContent=task.key;
  $("other").hidden=!cases.some(t=>t.ref===task.ref&&t.set!==task.set);
  $("other").textContent=task.set==="blocked"?"看原版起点":"看受阻起点";
  $("flags").textContent=(task.strict?"严格受阻　":"")+(task.mismatch?"初始 RGB 哈希有差异":"");
  $("instruction").textContent=task.text;
  $("metrics").replaceChildren(...pair.map(([code,dist,gap,time,xy],j)=>{
    const wrap=part("div",""),line=part("div","","metrics"),info=part("div","","info");
    const name=(+$("model").value?"Tiny · ":"")+(j?"BC":"JEPA");
    line.append(part("b",name,j?"b":"a"),part("strong",labels[code]+" · "+(xy.length/2-1)+" 步"));
    for(const s of [time.toFixed(2)+" 秒","飞行 "+dist.toFixed(2)+" m","终距 "+gap.toFixed(2)+" m"])
      info.append(part("span",s));
    wrap.append(line,info);return wrap;
  }));
  $("rule").textContent=task.target.length?
    "成功要求主动停机，机体与目标轮廓间距 ≤ 1.25 m。终距按机体轮廓计算。":
    "成功要求主动停机，至门口导航点的可通行最短距离 < 1.25 m。";
  panelPair(pair,task,seed);
  until=Math.max(...pair.map(f=>f[3]));
  $("slider").max=until;$("slider").value=until;
  draw();
}
function paint(canvas,indices,sec){
  const {pair,task}=chosen;
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(3,window.devicePixelRatio||1);
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  const g=canvas.getContext("2d");g.scale(dpr,dpr);
  const points=[...task.goal,...task.target,...pair[0][4],...pair[1][4]];
  const xs=points.filter((_,i)=>i%2===0),ys=points.filter((_,i)=>i%2);
  const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  const scale=Math.min((w-42)/Math.max(170,x1-x0),(h-66)/Math.max(160,y1-y0));
  const X=x=>w/2+(x-(x0+x1)/2)*scale,Y=y=>h/2-10-(y-(y0+y1)/2)*scale;
  function path(xy,n=xy.length){
    g.moveTo(X(xy[0]),Y(xy[1]));
    for(let i=2;i<n;i+=2)g.lineTo(X(xy[i]),Y(xy[i+1]));
  }
  function stroke(color,size){g.strokeStyle=color;g.lineWidth=size;g.stroke()}
  function fill(color){g.fillStyle=color;g.fill("evenodd")}
  function dot(x,y,r,c,edge){
    g.beginPath();g.arc(x,y,r,0,Math.PI*2);fill(c);stroke(edge,2);
  }
  g.fillStyle="#354357";g.fillRect(0,0,w,h);
  g.beginPath();for(const ring of rooms[task.room]){path(ring);g.closePath()}
  fill("#102b3c");stroke("#8195a6",1.1);
  const start=pair[0][4].slice(0,2),sx=X(start[0]),sy=Y(start[1]);
  const meter=100*scale;
  g.fillStyle="#536d7a";
  for(let x=sx%meter;x<w;x+=meter)for(let y=sy%meter;y<h;y+=meter)g.fillRect(x,y,1.6,1.6);
  if(task.target.length){
    g.beginPath();path(task.target);g.closePath();fill("#85633e");stroke("#ffd37c",2);
  }
  g.setLineDash([5,5]);g.beginPath();path([...start,...task.goal]);
  stroke("#c3cfd8",1.4);g.setLineDash([]);
  const xg=X(task.goal[0]),yg=Y(task.goal[1]);
  g.beginPath();g.moveTo(xg,yg-7);g.lineTo(xg+7,yg);g.lineTo(xg,yg+7);g.lineTo(xg-7,yg);
  g.closePath();fill("#ffe09b");stroke("#5b4123",1.7);
  g.lineJoin="round";g.lineCap="round";
  for(const i of indices){
    const [code,,,end,xy]=pair[i],done=sec>=end-.00001;
    const n=2*(1+shownFrame(pair[i],sec));
    const color=i?"#ffa07d":"#53e7cb",width=overlay&&!i?6:3.4;
    g.beginPath();path(xy,n);if(!overlay||!i)stroke("#09202a",width+2.7);stroke(color,width);
    const x=X(xy[n-2]),y=Y(xy[n-1]);
    dot(x,y,overlay&&!i?8:6,color,"#091f31");
    if(done&&code==="C"){
      g.beginPath();g.moveTo(x-6,y-6);g.lineTo(x+6,y+6);g.moveTo(x+6,y-6);g.lineTo(x-6,y+6);
      stroke("#561e21",6);stroke("#ff6663",3.5);
    }
  }
  g.beginPath();g.arc(sx,sy,6.5,0,Math.PI*2);stroke("#ffffff",2);
  g.beginPath();g.moveTo(14,h-22);g.lineTo(14,h-15);g.lineTo(14+meter,h-15);g.lineTo(14+meter,h-22);
  stroke("#f5fbff",1.8);
  g.fillStyle="#f5fbff";g.font="600 12px system-ui";g.fillText("1 m",21+meter,h-12);
  g.textAlign="right";g.fillText(w<180?"复盘":"仅供复盘",w-12,h-12);
}
// Controller dials are scaled for readability. Keep the numeric values unclamped.
function dials(canvas,roll,pitch,yawRate,delta,bank,tilt,color){
  const g=canvas.getContext("2d");
  canvas.width=1260;canvas.height=360;g.scale(3,3);
  g.lineCap="round";g.lineJoin="round";
  function line(x,y,u,v,shade,width=1){
    g.beginPath();g.moveTo(x,y);g.lineTo(u,v);
    g.strokeStyle=shade;g.lineWidth=width;g.stroke();
  }
  function disk(r,fill,edge,width=1){
    g.beginPath();g.arc(0,0,r,0,Math.PI*2);
    if(fill){g.fillStyle=fill;g.fill()}
    if(edge){g.lineWidth=width;g.strokeStyle=edge;g.stroke()}
  }
  function rim(x){
    g.save();g.translate(x,61);
    disk(55,"#0a1926","#446070",1.3);
    for(let i=0;i<60;i++){
      line(0,-52,0,i%5?-50:-47,i%5?"#445f73":"#92b5c5",i%5?1:1.6);
      g.rotate(Math.PI/30);
    }
    disk(45,"#142e40","#304f60");
  }
  function stick(x,u,v){
    rim(x);
    // Allow simultaneous full travel on both axes using a square gate.
    g.fillStyle="#0b2030";g.fillRect(-31,-31,62,62);
    for(let a=-30;a<=30;a+=15){
      const shade=a?"#233e50":"#527389";
      line(-30,a,30,a,shade);line(a,-30,a,30,shade);
    }
    const h=Math.max(-1,Math.min(1,u))*30,t=-Math.max(-1,Math.min(1,v))*30;
    const ring=Math.max(Math.abs(u),Math.abs(v))>1.001?"#ffd083":color;
    disk(4,null,"#7595a5",1.5);line(0,0,h,t,ring,3.5);
    g.translate(h,t);disk(9,"#051824",ring,2);disk(5,ring);disk(2,"#ffffff");
    g.restore();
  }
  stick(69,yawRate/59.59,delta/25);
  stick(351,roll/30,pitch/30);
  rim(210);
  g.save();disk(44);g.clip();
  // In Crazyflow +pitch is nose down. Ground rises on the display.
  g.rotate(-bank*Math.PI/180);g.translate(0,-tilt*1.45);
  g.fillStyle="#337da0";g.fillRect(-130,-240,260,240);
  g.fillStyle="#81563d";g.fillRect(-130,0,260,240);
  line(-90,0,90,0,"#fff4ce",2);
  for(let a=-60;a<=60;a+=5){
    if(!a)continue;
    const w=a%10?6:15;
    line(-w,a*1.45,w,a*1.45,"#d6e6e9",1);
  }
  g.restore();
  for(const sign of [-1,1]){
    line(35*sign,0,13*sign,0,"#ffd072",3);
    line(13*sign,0,13*sign,6,"#ffd072",3);
  }
  disk(3,"#ffd072","#193346");
  g.restore();
}
let channels=null;
const panes=[],signed=(n,d=1)=>(n>0?"+":"")+n.toFixed(d);
function shownFrame(f,sec){
  const last=f[4].length/2-1;
  return sec>=f[3]-.00001?last:Math.max(0,Math.min(last-1,Math.floor(sec*4)));
}
function panelPair(pair,task,seed){
  $("instruments").replaceChildren();
  $("readouts").replaceChildren();
  panes.length=0;
  if(!channels)return;
  pair.forEach(([code,,,end,xy],j)=>{
    const model=+$("model").value,name=(model?"Tiny · ":"")+(j?"BC":"JEPA");
    const source=channels[task.offset+6*model+2*seed+j];
    const wrap=part("div","","pod"),heading=part("div","","line");
    const status=part("span",""),canvas=part("canvas","");
    canvas.setAttribute("aria-label",name+" 左摇杆、实际姿态地平仪和右摇杆");
    heading.append(part("b",name),status);
    const axes=part("div","","axes");
    const numbers=["右转率 / 推力","实际地平仪","横滚 / 俯仰"].map(label=>{
      const block=part("div",""),value=part("b","");
      block.append(part("small",label),value);axes.append(block);return value;
    });
    const live=part("div","","live"),hud=part("div","","line");
    const rpy=part("table","","rpy"),action=part("div","","actions");
    const run=part("div","","line"),stop=part("span",""),pbar=part("div","");
    const track=part("div","","stopline"),readout=part("div","");
    live.append(hud,rpy);track.append(pbar);
    run.append(part("small","STOP 停机概率"),stop);
    wrap.append(heading,canvas,axes,live,action,run,track);
    $("instruments").append(wrap);$("readouts").append(readout);
    panes.push({source,name,code,canvas,numbers,hud,rpy,action,status,stop,pbar,readout,
                last:xy.length/2-1,step:-1,end});
  });
}
function instruments(sec){
  panes.forEach((pane,i)=>{
    const k=shownFrame(chosen.pair[i],sec);
    if(k===pane.step)return;
    pane.step=k;
    const {name,source,last,code}=pane;
    const [states,commands,stops,timings]=source,done=k===last;
    const m=Math.min(k,last-1),decision=Math.min(k,stops.length-1);
    const command=commands[m],prev=commands[k-1],stop=stops[decision]/10000;
    const v=states[k].map((x,a)=>x/scale[a]),power=100*(v[3]/hover-1);
    const time=done?pane.end:k/4;
    const speed=Math.hypot(...v.slice(11,14));
    const turn=command?command[3]/25:0;
    const tag=done?"末次":"当前";
    const cmd=(c,t)=>signed(c[t]/10)+" / "+signed(c[t+1]/10)+" cm / "+
                     signed(c[t+2]/100)+"°";
    pane.status.textContent=time.toFixed(3)+" s　"+(done?labels[code]+" · 末次控制":
      "执行第 "+(k+1)+" / "+last+" 步");
    dials(pane.canvas,v[0],v[1],turn,power,v[4],v[5],i?"#ffa07d":"#53e7cb");
    pane.numbers[0].textContent=signed(turn)+"°/s";
    pane.numbers[1].textContent="高度 "+v[10].toFixed(3)+" m";
    pane.numbers[2].textContent=signed(v[0])+"° / "+signed(v[1])+"°";
    const thrust=part("span","推力差 "+signed(power)+"%");
    pane.hud.replaceChildren(thrust,part("span","速度 "+speed.toFixed(2)+" m/s"),
      part("span","推力 "+v[7].toFixed(3)+" N"));
    const header=["角度 °","横滚 R","俯仰 P","偏航 Y"],sample=[];
    for(const [index,fields] of [header,
          [tag+"设定",...v.slice(0,3).map(x=>signed(x))],
          ["实际",...v.slice(4,7).map(x=>signed(x))]].entries()){
      const tr=part("tr","");
      for(const field of fields)tr.append(part(index?"td":"th",field));
      sample.push(tr);
    }
    pane.rpy.replaceChildren(...sample);
    const limit=command?.[0]?" · 已限幅":"";
    pane.action.textContent=command?tag+"下发　"+cmd(command,1)+limit:"未发出动作";
    pane.stop.textContent=pct(stop)+(decision<k?" · 末次":done?" · 已停机":"");
    pane.pbar.style.width=pct(stop);
    const table=[part("b",name,i?"b":"a")];
    function add(label,value){
      const line=part("div","","line");
      line.append(part("span",label),part("b",value));table.push(line);
    }
    function vector(values,precision){
      return values.map(x=>x.toFixed(precision)).join(" / ");
    }
    add("三轴顺序","前移 / 右移 / 顺时针转角");
    if(command){
      add(tag+"策略输出",cmd(command,4));
      add(tag+"下发动作",cmd(command,1));
      if(!+$("model").value){
        add("跟踪器原始动作",cmd(command,10));
        add("相对航点 · 前 / 右",vector(command.slice(13,15).map(x=>x/1000),2)+" m");
        add("模拟 ToF · 各向最小净空","前 / 右 / 后 / 左");
        add("净空 m",vector(command.slice(15,19).map(x=>x/1000),2));
      }
    }
    add("上个动作实际位移",prev?cmd(prev,7):"尚未执行");
    add("位置 XYZ · m",vector(v.slice(8,11),3));
    add("世界速度 XYZ · m/s",vector(v.slice(11,14),3));
    add("机体角速度 XYZ · °/s",vector(v.slice(14,17),1));
    add("悬停推力",hover.toFixed(4)+" N");
    add("总推力 · 设定 / 实际",vector([v[3],v[7]],4)+" N");
    add("电机 M1 / M2 · rpm",vector(v.slice(17,19),0));
    add("电机 M3 / M4 · rpm",vector(v.slice(19,21),0));
    add("渲染 / 决策 / 执行 · ms",vector(timings[decision].map(x=>x/100),2));
    pane.readout.replaceChildren(...table);
  });
}
async function decode(payload){
  const raw=atob(payload),bytes=new Uint8Array(raw.length);
  for(let n=0;n<raw.length;n++)bytes[n]=raw.charCodeAt(n);
  const body=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  channels=await new Response(body).json();
  $("scaleNote").textContent=
    "选中时间轴后按 ← / → 逐拍查看。"+
    "左杆向右为顺时针偏航率（±59.59°/s），向上为推力设定高于悬停（±25%）。"+
    "右杆向右为正横滚，向上为正俯仰前倾（均为 ±30°）。下发顺序为前移、右移、顺时针转角。";
  if(chosen){panelPair(chosen.pair,chosen.task,chosen.seed);draw()}
}
function draw(){
  if(!chosen)return;
  const sec=+$("slider").value;
  $("time").textContent=sec.toFixed(2)+" / "+until.toFixed(2)+" s";
  $("maps").classList.toggle("overlay",overlay);$("right").hidden=overlay;
  paint($("left"),overlay?[0,1]:[0],sec);
  if(!overlay)paint($("right"),[1],sec);
  instruments(sec);
}
function pause(){clearInterval(clock);clock=0;$("play").textContent="回放"}
$("play").onclick=()=>{
  if(clock){pause();return}
  const slider=$("slider");if(+slider.value>=until-.00001)slider.value=0;
  let start=performance.now(),position=+slider.value;
  $("play").textContent="暂停";draw();
  clock=setInterval(()=>{
    const now=performance.now();
    const sec=position+(now-start)*$("speed").value/1000;
    position=sec;start=now;
    slider.value=Math.min(sec,until);draw();
    if(sec>=until)pause();
  },60);
};
$("slider").oninput=()=>{pause();draw()};
$("slider").onkeydown=e=>{
  if(!chosen||!["ArrowLeft","ArrowRight"].includes(e.key))return;
  e.preventDefault();pause();
  const slider=e.currentTarget,t=+slider.value,ends=chosen.pair.map(f=>f[3]);
  // Include first contact even when it falls between two policy updates.
  slider.value=e.key==="ArrowRight"
    ?Math.min(until,(Math.floor(t*4)+1)/4,...ends.filter(x=>x>t))
    :Math.max(0,(Math.ceil(t*4)-1)/4,...ends.filter(x=>x<t));
  draw();
};
$("overlay").onclick=()=>{
  overlay=!overlay;$("overlay").setAttribute("aria-pressed",overlay);draw();
};
$("prev").onclick=()=>select(index-1);$("next").onclick=()=>select(index+1);
$("other").onclick=()=>{
  $("dataset").value=chosen.task.set==="blocked"?"standard":"blocked";
  $("search").value="";$("result").value="all";updateRooms();update();
};
$("dataset").onchange=()=>{updateRooms();update()};
for(const id of ["room","model","seed","result"])$(id).onchange=update;
$("search").oninput=update;
$("reset").onclick=()=>{
  for(const id of ["dataset","model","seed","result","room"])$(id).selectedIndex=0;
  $("search").value="";overlay=false;$("overlay").setAttribute("aria-pressed","false");
  chosen=null;updateRooms();update();
};
window.addEventListener("resize",draw);
$("total").textContent=cases.length+" 个起点　/　"+
  Object.keys(rooms).length+" 间　/　"+cases.length*12+" 次飞行";
updateRooms();update();
decode(bundle.archive).catch(()=>{
  $("scaleNote").textContent="遥测解码失败，请使用支持 gzip 解压的新版浏览器。";
});
delete bundle.archive;
</script></body></html>"""


def main() -> None:
    """Generate the self-contained viewer from the two completed experiment directories."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--root", type=Path, default=Path("/nav/runs/field"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    build(a.nav, a.root, a.out)


if __name__ == "__main__":
    main()
