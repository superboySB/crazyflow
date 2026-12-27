"""Build an offline Chinese trajectory viewer for four Crazyflow policies."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

SUITES = {
    "nominal": ("标准场地", "固定起终点与方柱，无风"),
    "wind": ("有风扰动", "每轴位置偏移 ±0.18 m，水平风加速度每轴 ±0.38 m/s²"),
    "stress": ("强风测试", "每轴位置偏移 ±0.25 m，水平风加速度每轴 ±1.25 m/s²"),
}


def intervals(flags: np.ndarray) -> list[list[int]]:
    """Inclusive frame indices for every contiguous run of 20 ms violation flags."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return (edges.reshape(-1, 2) - [0, 1]).tolist()


def payload(path: Path) -> str:
    """Keep all recorded positions and headings as little-endian floats in one HTML file."""
    with np.load(path, allow_pickle=False) as a:
        names = a["names"].tolist()
        methods = a["methods"].tolist()
        dt = float(a["dt"])
        indices = a["indices"] if "indices" in a else None
        pos, quat, violation = a["pos"], a["quat"], a["violation"]
        goals, boxes = a["goals"], a["boxes"]
    if not names or not set(names) <= SUITES.keys() or len(names) != len(set(names)):
        raise ValueError(f"Expected distinct scenario names from {tuple(SUITES)}")
    if len(methods) != 4 or len(set(methods)) != 4 or not all(isinstance(m, str) for m in methods):
        raise ValueError("Expected four named policies")
    n = len(names)
    if indices is not None and (
        indices.shape != (n,) or indices.dtype.kind not in "iu" or (indices < 0).any()
    ):
        raise ValueError("Expected one non-negative sample index per scenario")
    if (
        pos.ndim != 5
        or pos.shape[:2] != (n, 4)
        or pos.shape[2] < 2
        or pos.shape[3:] != (4, 3)
        or quat.shape != (*pos.shape[:-1], 4)
        or violation.shape != pos.shape[:3]
        or goals.shape != (n, 4, 2)
        or boxes.shape != (n, 5, 2)
        or not np.isclose(dt, 0.02)
    ):
        raise ValueError("Expected 50 Hz recordings with four drones and five pillars")
    if not all(np.isfinite(v).all() for v in (pos, quat, goals, boxes, violation)):
        raise ValueError("Non-finite recording")
    x, y, z, w = np.moveaxis(quat, -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    poses = np.concatenate([pos, yaw[..., None]], -1).astype("<f4")
    scenes = [
        dict(
            name=name,
            sample=int(indices[i]) if indices is not None else None,
            title=SUITES[name][0],
            note=SUITES[name][1],
            goals=goals[i].tolist(),
            boxes=boxes[i].tolist(),
            events=[intervals(f.astype(bool)) for f in violation[i]],
            tracks=base64.b64encode(poses[i].tobytes()).decode("ascii"),
        )
        for i, name in enumerate(names)
    ]
    data = dict(scenes=scenes, methods=methods, frames=pos.shape[2], dt=dt)
    return json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';
  script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>四机交叉换位 · Crazyflow 飞行回放</title>
<style>
:root {
  color-scheme: dark;
  --bg:#0a111d; --panel:#142132; --line:#2b3f54; --muted:#a1b5ca;
  --text:#f0f6fe; --accent:#64e7d5; --ok:#86e4b2; --warn:#ff9678;
}
* {box-sizing:border-box}
body {
  margin:0; color:var(--text); background:var(--bg);
  font:15px/1.5 "Segoe UI","PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
  font-variant-numeric:tabular-nums;
}
main {width:min(1600px,96%);margin:auto;padding:24px 0}
h1,h2,p {margin:0}
h1 {font-size:clamp(22px,2.2vw,32px);line-height:1.25}
h2 {font-size:clamp(16px,1.35vw,21px);letter-spacing:-.35px}
small,.muted {color:var(--muted)}
button,select {font:inherit;color:inherit;cursor:pointer;touch-action:manipulation}
button,select,details {border:1px solid var(--line);background:var(--panel);border-radius:9px}
button,select {
  display:inline-flex;align-items:center;justify-content:center;
  padding:7px 13px;min-height:39px;white-space:nowrap;gap:6px
}
button:hover,select:hover {background:#23394c}
button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible {
  outline:2px solid var(--accent);outline-offset:3px
}
button:disabled {opacity:.45;cursor:default}
button[aria-pressed=true],#play {background:var(--accent);color:#082028;font-weight:700}
button[hidden],div[hidden],span[hidden] {display:none!important}
.flex,.between {display:flex;align-items:center;gap:10px}
.between {justify-content:space-between}
.brand {font:600 12px/1.6 system-ui,sans-serif;letter-spacing:1.5px;color:var(--accent)}
#suites,#mode {background:var(--panel);padding:4px;border:1px solid var(--line);border-radius:12px}
#suites button,#mode button {border:0;min-height:34px;padding:5px 12px}
#setup {margin:16px 0 12px;flex-wrap:wrap;gap:8px}
#scenario {font-size:14px;color:var(--muted)}
#selection {font-size:13px;color:var(--muted);margin:0 0 12px}
#compare {gap:8px;flex-wrap:wrap}
#pairs select {font-size:14px;padding:6px}
#transport {
  position:sticky;top:0;z-index:2;border:1px solid var(--line);
  border-radius:14px;background:#101d2c;padding:12px 16px;
  display:flex;align-items:center;gap:14px;flex-wrap:wrap
}
#play {min-width:95px;border:0}
#play svg {width:16px;height:16px}
.steps,.controls {gap:6px}
.steps button {font:700 20px/1 system-ui;width:36px;padding:4px}
#clock {font:600 16px/1.4 ui-monospace,monospace;white-space:nowrap}
#clock small {font-size:13px;font-weight:500}
#rail {flex:1 1 180px;position:relative;height:38px}
#rail input {
  position:absolute;inset:0;width:100%;height:100%;margin:0;
  appearance:none;background:none;cursor:pointer;touch-action:pan-y
}
#rail input::-webkit-slider-thumb {
  appearance:none;background:var(--text);border:3px solid var(--accent);
  width:17px;height:17px;border-radius:50%;box-shadow:0 1px 5px #07111b
}
#rail input::-moz-range-thumb {
  width:13px;height:13px;background:white;border:3px solid var(--accent);border-radius:50%
}
#track {height:6px;border-radius:5px;position:absolute;inset:16px 8px;background:#30465f}
#progress {height:100%;border-radius:5px;background:var(--accent)}
#track i {position:absolute;top:-3px;height:12px;background:var(--warn);min-width:3px}
#events {display:flex;gap:8px;flex-wrap:wrap;width:100%;max-height:125px;overflow:auto}
#events button,#showEvents:not(:disabled) {color:var(--warn)}
#legend {color:var(--muted);font-size:13px;gap:8px 16px;flex-wrap:wrap;padding:12px 2px}
#legend span {display:inline-flex;align-items:center;gap:6px}
#legend i {display:inline-block;width:14px;height:14px}
#legend .ring {border:2px dashed var(--muted);border-radius:50%}
#legend .box {background:#e97855;border:2px solid #9f543d;border-radius:3px}
#legend .dot {background:var(--warn);border-radius:50%;width:9px;height:9px}
#legend button {font-size:13px;min-height:28px;padding:2px 9px}
#focus {margin-left:auto}
#grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}
#grid.pair {max-width:960px;margin:auto;grid-template-columns:repeat(2,minmax(0,1fr))}
article {background:var(--panel);border:1px solid var(--line);border-radius:15px;overflow:hidden}
.cardHead {padding:14px 14px 10px}
.amount {white-space:nowrap;font-size:15px;font-weight:700}
.state {height:26px;margin-top:5px;font-size:13px}
.status {color:var(--ok);white-space:nowrap}
.status::before {content:"";background:currentColor;display:inline-block;width:8px;
  height:8px;border-radius:50%;margin-right:6px}
.bad {color:var(--warn)!important}
.jump {min-height:26px;padding:0;border:none;color:var(--warn);font-size:12px}
canvas {display:block;width:100%;aspect-ratio:1/1;background:#111d2c}
table {width:100%;box-sizing:border-box;border-spacing:0;text-align:right;padding:6px 11px 10px}
th {font-weight:500;font-size:13px;color:var(--muted);padding:4px 0}
table {table-layout:fixed}
th:first-child,td:first-child {text-align:left;width:16%}
th:last-child {width:32%}
td {padding:4px 0;border-top:1px solid var(--line);font:15px/1.5 ui-monospace,monospace}
td button {
  color:var(--drone);border:1px solid transparent;padding:0;
  min-height:25px;width:29px;font-weight:800
}
td button[aria-pressed=true] {background:var(--drone);color:var(--bg)}
.arrived {color:var(--ok);font-weight:700}
footer {display:flex;gap:14px;align-items:center;justify-content:space-between;
  color:var(--muted);font-size:13px;padding:16px 0 8px;flex-wrap:wrap}
details {padding:9px 14px;font-size:14px;color:var(--muted)}
details p {margin:6px 0}
summary {cursor:pointer;color:var(--text)}
@media(max-width:1170px) {
  #grid {grid-template-columns:repeat(2,minmax(0,1fr))}
  #transport {gap:9px;padding:10px}
  #rail {flex-basis:130px}
  main {max-width:960px}
}
@media(max-width:820px) {
  #rail {flex-basis:100%;order:1;height:32px}
  #track {top:13px}
  #events {order:2}
  #transport {justify-content:space-between}
  #scenario {order:2;width:100%;font-size:13px}
}
@media(max-width:650px) {
  main {padding:14px 0;width:96%}
  header.between {align-items:stretch;flex-direction:column}
  header svg {width:37px}
  #suites,#mode,#compare {display:flex;width:100%;gap:3px}
  #suites button,#mode button,#pairs select {flex:1;min-width:0;font-size:14px;padding:4px}
  #pairs {width:100%;padding-top:4px}
  #setup {margin:9px 0}
  #transport {display:grid;grid-template-columns:max-content 1fr 68px;gap:5px;padding:8px;
    grid-template-areas:"ctrl clock speed" "rail rail log" "events events events"}
  .controls {grid-area:ctrl}
  #clock {grid-area:clock;text-align:center}
  #rail {grid-area:rail}
  #speed {grid-area:speed}
  #showEvents {grid-area:log}
  #events {grid-area:events}
  #play {min-width:58px;padding:6px 9px}
  .steps button {width:28px}
  .controls,.steps {gap:3px}
  #clock {font-size:14px}
  #clock small {font-size:11px}
  select,#showEvents {font-size:13px;padding:4px}
  #showEvents {min-width:45px}
  #rail {height:28px}
  #track {top:11px}
  #legend {padding:9px 1px;gap:5px 10px;font-size:12px}
  #legend button {font-size:12px}
  #focus {display:none!important}
  #trail {margin-left:auto}
  #grid,#grid.pair {gap:7px}
  article {border-radius:9px}
  .cardHead {padding:7px}
  h2,.amount {font-size:clamp(12px,3.5vw,16px)}
  .state {font-size:11px;height:22px;margin-top:1px}
  .cardHead .between {gap:2px}
  .status::before {width:6px;height:6px;margin-right:4px}
  .jump {font-size:11px}
  table {padding:2px 6px 6px}
  th {font-size:11px}
  td {font-size:clamp(10px,2.8vw,13px);padding:1px 0}
  td button {min-height:24px;width:18px;padding:0}
  footer {font-size:12px;gap:5px;padding:9px 0}
}
@media(max-width:375px) {
  #play {min-width:34px}
  #play span {display:none}
  #legend {font-size:11px;gap:5px 7px}
  #scenario {font-size:12px}
  #clock small {display:none}
  #legend i {width:10px;height:10px}
  footer {font-size:11px}
  td button {width:14px}
  table {padding:2px 4px 4px}
}
</style>
</head>
<body>
<main>
<header class="between">
  <div class="flex">
    <svg width="48" height="48" viewBox="0 0 48 48" fill="none" aria-hidden="true">
      <path d="M7 7 Q26 5 41 41 M41 7 Q28 38 7 41" stroke="#6193af" stroke-width="2"/>
      <circle cx="7" cy="7" r="5" fill="#3fe4cd"/><circle cx="41" cy="7" r="5" fill="#85a9ff"/>
      <circle cx="7" cy="41" r="5" fill="#ffc74e"/><circle cx="41" cy="41" r="5" fill="#ff86c4"/>
    </svg>
    <div><div class="brand">CRAZYFLOW · CF21B_500</div><h1>四机交叉换位</h1></div>
  </div>
  <div id="suites" role="group" aria-label="场景"></div>
</header>
<div id="setup" class="between">
  <div class="flex" id="compare">
    <div id="mode" role="group" aria-label="对比方式">
      <button id="all" aria-pressed="true">四路同屏</button>
      <button id="two" aria-pressed="false">两两对比</button>
    </div>
    <div class="flex" id="pairs" hidden>
      <select id="left" aria-label="左侧方法"></select>
      <span class="muted">与</span>
      <select id="right" aria-label="右侧方法"></select>
    </div>
  </div>
  <p id="scenario"></p>
</div>
<p id="selection" hidden>强风测试选取四种方法首次出现成败分歧的样本。若均无分歧，则取样本 0。
单局结果仅供观察轨迹。</p>
<div id="transport">
  <div class="controls flex">
    <button id="play" aria-label="播放">
      <svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor"/></svg>
      <span>播放</span>
    </button>
    <div class="steps flex">
      <button id="reset" aria-label="回到起点" title="回到起点">↺</button>
      <button id="back" aria-label="上一帧" title="上一帧">‹</button>
      <button id="next" aria-label="下一帧" title="下一帧">›</button>
    </div>
  </div>
  <div id="clock"><span></span><small></small></div>
  <div id="rail">
    <div id="track"><div id="progress"></div></div>
    <input type="range" id="time" min="0" step="1" value="0" aria-label="回放时间"/>
  </div>
  <select id="speed" aria-label="播放速度">
    <option value=".25">0.25×</option><option value=".5">0.5×</option>
    <option value="1" selected>1×</option><option value="2">2×</option>
  </select>
  <button id="showEvents" aria-expanded="false" aria-controls="events"></button>
  <div id="events" hidden></div>
</div>
<div id="legend" class="flex">
  <span><i class="ring"></i>目标半径 0.25 m</span>
  <span><i class="box"></i>方柱及禁区</span>
  <span><i class="dot"></i>违规区间</span>
  <span id="focus">点击机号高亮</span>
  <button id="trail" aria-pressed="true">轨迹</button>
</div>
<section id="grid" aria-label="飞行对比"></section>
<footer>
  <span>水平距离（m） · 机间距 ≥ 0.48 · 柱距 ≥ 0.12 · 到达 ✓</span>
  <span>轨迹 50 Hz · 安全检查 500 Hz</span>
</footer>
<details>
  <summary>如何判定成功和查看违规</summary>
  <p>回放使用各方法的第一个训练种子。标准场地和有风扰动均展示样本 0。
  强风测试把水平风加速度上限从每轴 0.50 m/s² 调至 1.25 m/s²，优先展示首次出现成败分歧的样本。</p>
  <p>每架飞机飞向同色虚线圆。表格显示各机与最近队友、最近方柱表面和目标中心的水平距离。
  目标距列的 ✓ 表示该机当前位于目标区，点击机号可同时高亮各路的同一架飞机。</p>
  <p>全程机间距至少 0.48 m，柱距至少 0.12 m，横纵坐标绝对值均不超过 2.7 m，高度在 0.7–1.3 m。
  末帧四机均在目标区且全程无违规，才算成功。</p>
  <p>橙色标记表示违规时段，按各方法分别计数。每 20 ms 的位置采样对应前 10 个物理步的检查结果。
  点击违规记录跳至首次触发的采样帧。短暂违规时，该帧的距离可能已恢复。表中数值四舍五入。</p>
  <p>空格播放或暂停，左右方向键逐帧查看，Home 回到起点，End 跳到末帧。切换方法或场景时保留当前时刻。
  本页展示录制的仿真轨迹，场地图为俯视示意。</p>
</details>
</main>
<template id="card">
<article>
  <div class="cardHead">
    <div class="between"><h2></h2><span class="amount"></span></div>
    <div class="between state">
      <span class="status"></span><button class="jump" hidden></button>
    </div>
  </div>
  <canvas role="img"></canvas>
  <table>
    <thead><tr><th>机号</th><th>机间距</th><th>柱距</th><th>目标距</th></tr></thead>
    <tbody></tbody>
  </table>
</article>
</template>
<script id="data" type="application/json">__RECORDING__</script>
<script>
'use strict';
const $ = selector => document.querySelector(selector);
const {scenes,methods,frames,dt} = JSON.parse($('#data').textContent);
const last = frames - 1, seconds = k => (k * dt).toFixed(2);
const colors = ['#ffc74e','#3fe4cd','#ff86c4','#85a9ff'];
const letters = 'ABCD', size = 720, center = size / 2, unit = size / 6.14;
const px = x => center + unit * x, py = y => center - unit * y;
let current, poses, cards, field, index = 0, pair = false, focus = -1, trails = true;
let playing = false, reference, start, token;
const pressed = (el, state) => el.setAttribute('aria-pressed', String(state));
const offset = (m,k,a) => ((m*frames + k)*4 + a)*4;

function circle(ctx,x,y,r,fill,stroke,width) {
  ctx.beginPath();
  ctx.arc(x,y,r,0,2*Math.PI);
  if (fill) { ctx.fillStyle=fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle=stroke; ctx.lineWidth=width; ctx.stroke(); }
}

function background() {
  const map = document.createElement('canvas');
  map.width = map.height = size;
  const c = map.getContext('2d');
  c.fillStyle = '#111d2c';
  c.fillRect(0,0,size,size);
  const p = px(-2.7), w = 5.4*unit;
  c.fillStyle = '#1a2b3e';
  c.fillRect(p,p,w,w);
  c.lineWidth = 2;
  c.strokeStyle = '#304359';
  c.beginPath();
  for (let i=-4;i<=4;i++) {
    const t = px(i*.6);
    c.moveTo(t,p); c.lineTo(t,p+w);
    c.moveTo(p,t); c.lineTo(p+w,t);
  }
  c.stroke();
  c.strokeStyle = '#667e96';
  c.strokeRect(p,p,w,w);
  for (const [x,y] of current.boxes) {
    const u = px(x), v = py(y), r = .28*unit, d = .16*unit;
    c.save();
    c.beginPath();
    if (c.roundRect) c.roundRect(u-r,v-r,2*r,2*r,.12*unit);
    else c.rect(u-r,v-r,2*r,2*r);
    c.fillStyle = '#ff774329';
    c.fill();
    c.strokeStyle = '#fb8c68';
    c.lineWidth = 3;
    c.stroke();
    c.fillStyle = '#f0734b';
    c.fillRect(u-d,v-d,2*d,2*d);
    c.beginPath();
    c.rect(u-d,v-d,2*d,2*d);
    c.clip();
    c.beginPath();
    for (let j=-3*d;j<d;j+=14) {
      c.moveTo(u+j,v+d);
      c.lineTo(u+j+2*d,v-d);
    }
    c.lineWidth=5;
    c.strokeStyle='#923b2a';
    c.stroke();
    c.restore();
  }
  return map;
}

function drawBoard({canvas,m},points) {
  const resolution = Math.ceil(canvas.clientWidth * Math.min(devicePixelRatio || 1, 2));
  if (canvas.width!==resolution || canvas.height!==resolution) {
    canvas.width = canvas.height = resolution;
  }
  const c = canvas.getContext('2d');
  const ratio = resolution/size;
  c.setTransform(ratio,0,0,ratio,0,0);
  c.drawImage(field,0,0);
  c.textAlign = 'center';
  c.textBaseline = 'middle';
  c.font = 'bold 27px sans-serif';
  c.lineJoin = c.lineCap = 'round';
  // Every line ends at the current sample. No future positions or interpolated waypoints.
  for (let a=0;a<4;a++) {
    const color = colors[a], [gx,gy] = current.goals[a];
    c.save();
    if (focus!==-1 && focus!==a) c.globalAlpha = .22;
    if (trails && index>0) {
      c.strokeStyle = color;
      for (const tail of [false,true]) {
        c.beginPath();
        const first = tail ? Math.max(0,index-25) : 0;
        for (let k=first;k<=index;k++) {
          const p = offset(m,k,a);
          c.lineTo(px(poses[p]),py(poses[p+1]));
        }
        c.lineWidth = tail ? 7 : 5;
        c.strokeStyle = tail ? color : color+'99';
        c.stroke();
      }
    }
    c.setLineDash([11,10]);
    circle(c,px(gx),py(gy),unit*.25,points[a].reached ? color+'44' : null,color,4);
    c.setLineDash([]);
    c.fillStyle = color;
    c.fillText(letters[a],px(gx),py(gy)-Math.sign(gy)*49);
    c.restore();
  }
  points.forEach(({x,y,yaw,near,gap,z},a) => {
    c.save();
    c.translate(px(x),py(y));
    if (focus!==-1 && focus!==a) c.globalAlpha = .45;
    const crossed = near<.48 || gap<.12 || Math.max(Math.abs(x),Math.abs(y))>2.7 ||
                    z<.7 || z>1.3;
    if (crossed || a===focus) circle(c,0,0,31,null,crossed?'#ff684a':'#fff',4);
    c.save();
    c.rotate(-yaw);
    for (const i of [-14,14]) {
      for (const j of [-14,14]) circle(c,i,j,7,'#0c1728',colors[a],3);
    }
    c.restore();
    circle(c,0,0,17,colors[a],'#101b2a',2);
    c.fillStyle = '#091625';
    c.font = 'bold 24px sans-serif';
    c.fillText(letters[a],0,1);
    c.restore();
  });
}

function sample(m) {
  const points = current.goals.map(([gx,gy],a) => {
    const p = offset(m,index,a);
    const [x,y,z,yaw] = poses.subarray(p,p+4);
    const error = Math.hypot(x-gx,y-gy);
    const gap = Math.min(...current.boxes.map(([u,v]) =>
      Math.hypot(Math.max(0,Math.abs(x-u)-.16),Math.max(0,Math.abs(y-v)-.16))));
    return {x,y,z,yaw,error,gap,reached:error<=.25};
  });
  points.forEach((point,a) => {
    point.near = Infinity;
    points.forEach(({x,y},b) => {
      if (a===b) return;
      const d = Math.hypot(point.x-x,point.y-y);
      if (d<point.near) {point.near=d;point.other=letters[b];}
    });
  });
  return points;
}

function makeCard(m) {
  const el = $('#card').content.firstElementChild.cloneNode(true);
  el.querySelector('h2').textContent = methods[m];
  const canvas = el.querySelector('canvas');
  canvas.setAttribute('aria-label',methods[m]+' 四机俯视轨迹');
  const events = current.events[m];
  if (events.length) {
    const jump = el.querySelector('.jump');
    const first = events[0][0];
    jump.hidden = false;
    jump.textContent = '首次 '+seconds(first)+' s';
    jump.title = '跳到首个违规采样帧';
    jump.onclick = () => seek(first);
  }
  const body = el.querySelector('tbody');
  const rows = colors.map((color,a) => {
    const row = body.insertRow();
    const button = document.createElement('button');
    button.style.setProperty('--drone',color);
    button.textContent = letters[a];
    button.setAttribute('aria-label','高亮 '+letters[a]+' 机');
    button.onclick = () => {focus = focus===a ? -1 : a; paint();};
    row.insertCell().append(button);
    return {button,near:row.insertCell(),gap:row.insertCell(),goal:row.insertCell()};
  });
  $('#grid').append(el);
  const status=el.querySelector('.status'), count=el.querySelector('.amount');
  return {m,canvas,events,rows,status,count};
}

function updateCard(card) {
  const {m,status,events,rows,count} = card;
  const points = sample(m);
  const arrived = points.filter(p=>p.reached).length;
  count.textContent = arrived+'/4 到达';
  count.classList.toggle('arrived',arrived===4);
  const during = events.some(([start,end])=>start<=index && index<=end);
  const failed = events.length>0 && index>=events[0][0];
  status.classList.toggle('bad',failed || (index===last && arrived<4));
  status.textContent = during ? '当前违规' : failed ? '曾违规' :
    index===last ? (arrived===4 ? '成功' : '未到齐') : '未违规';
  points.forEach((p,a) => {
    const {button,near,gap,goal} = rows[a];
    pressed(button,focus===a);
    button.title = '高度 '+p.z.toFixed(3)+' m';
    near.textContent = p.near.toFixed(3);
    near.title = '最近队友为 '+p.other+' 机';
    near.classList.toggle('bad',p.near<.48);
    gap.textContent = p.gap.toFixed(3);
    gap.classList.toggle('bad',p.gap<.12);
    goal.textContent = (p.reached?'✓ ':'')+p.error.toFixed(3);
    goal.classList.toggle('arrived',p.reached);
  });
  drawBoard(card,points);
}

function paint() {
  $('#time').value = index;
  $('#time').setAttribute('aria-valuetext',seconds(index)+' 秒');
  $('#progress').style.width = 100*index/last+'%';
  $('#clock span').textContent = seconds(index);
  $('#back').disabled = index===0;
  $('#next').disabled = index===last;
  $('#focus').textContent = focus<0 ? '点击机号高亮' : '已高亮 '+letters[focus]+' 机';
  cards.forEach(updateCard);
}

function showEvents(show) {
  $('#events').hidden = !show;
  $('#showEvents').setAttribute('aria-expanded',String(show));
}

function build() {
  $('#grid').replaceChildren();
  $('#grid').classList.toggle('pair',pair);
  $('#pairs').hidden = !pair;
  pressed($('#all'),!pair);
  pressed($('#two'),pair);
  const chosen = pair ? [Number($('#left').value),Number($('#right').value)] : [0,1,2,3];
  cards = chosen.map(makeCard);
  showEvents(false);
  $('#events').replaceChildren();
  $('#track').querySelectorAll('i').forEach(mark=>mark.remove());
  const entries = cards.flatMap(({m,events})=>events.map(([a,b])=>({m,a,b})));
  $('#showEvents').textContent = '违规 '+entries.length+' 段';
  $('#showEvents').disabled = !entries.length;
  for (const {m,a,b} of entries.sort((x,y)=>x.a-y.a)) {
    const from = Math.max(0,a-1);
    const stripe = document.createElement('i');
    stripe.style.left = 100*from/last+'%';
    stripe.style.width = 100*(b-from)/last+'%';
    $('#track').append(stripe);
    const jump = document.createElement('button');
    jump.textContent = methods[m]+'  '+seconds(from)+'–'+seconds(b)+' s';
    jump.onclick = () => {seek(a); showEvents(false);};
    $('#events').append(jump);
  }
  paint();
}

function scenario(scene) {
  current = scene;
  const bytes = Uint8Array.from(atob(scene.tracks),c=>c.charCodeAt(0));
  poses = new Float32Array(bytes.buffer);
  const label = scene.sample===null ? '' : '样本 '+scene.sample+'  ·  ';
  $('#scenario').textContent = label+scene.note;
  $('#selection').hidden = scene.name!=='stress';
  for (const button of $('#suites').children) pressed(button,button.dataset.id===scene.name);
  field = background();
  build();
}

function pause() {
  playing = false;
  cancelAnimationFrame(token);
  $('#play path').setAttribute('d','M3 1 L15 8 L3 15 Z');
  $('#play span').textContent = '播放';
  $('#play').setAttribute('aria-label','播放');
}

function seek(k) {
  pause();
  index=Math.max(0,Math.min(k,last));
  paint();
}

function tick(now) {
  if (!playing) return;
  const step = Math.floor(Math.max(0,now-start)*Number($('#speed').value)/(1000*dt));
  const frame = Math.min(last,reference+step);
  if (frame!==index) {index=frame;paint();}
  if (index===last) pause();
  else token=requestAnimationFrame(tick);
}

function play() {
  if (index===last) seek(0);
  reference=index;
  start=performance.now();
  playing=true;
  $('#play path').setAttribute('d','M3 1 H7 V15 H3 Z M10 1 H14 V15 H10 Z');
  $('#play span').textContent = '暂停';
  $('#play').setAttribute('aria-label','暂停');
  token=requestAnimationFrame(tick);
}

for (const scene of scenes) {
  const button = document.createElement('button');
  button.textContent=scene.title;
  button.dataset.id=scene.name;
  button.onclick=()=>{pause(); scenario(scene);};
  $('#suites').append(button);
}
for (const [side,opposite] of [['left','right'],['right','left']]) {
  const sel = $('#'+side), other = $('#'+opposite);
  methods.forEach((name,i)=>sel.add(new Option(name,i)));
  sel.value = side==='left' ? 0 : 3;
  sel.onchange = () => {
    if (sel.value===other.value) {
      other.value=cards[side==='left'?0:1].m;
    }
    build();
  };
}
$('#all').onclick=()=>{pair=false;build();};
$('#two').onclick=()=>{pair=true;build();};
$('#trail').onclick=()=>{trails=!trails;pressed($('#trail'),trails);paint();};
$('#showEvents').onclick=()=>showEvents($('#events').hidden);
$('#play').onclick=()=>playing?pause():play();
$('#reset').onclick=()=>seek(0);
$('#back').onclick=()=>seek(index-1);
$('#next').onclick=()=>seek(index+1);
$('#time').max=last;
$('#time').onpointerdown=pause;
$('#time').oninput=e=>seek(Number(e.target.value));
$('#speed').onchange=()=>{if (playing) {pause();play();}};
$('#clock small').textContent=' / '+seconds(last)+' s';
document.addEventListener('keydown',e=>{
  if (e.altKey || e.metaKey || e.ctrlKey || e.target.matches('select,summary')) return;
  if (e.code==='Space' && !e.target.matches('button')) $('#play').click();
  else if (e.key==='ArrowLeft') seek(index-1);
  else if (e.key==='ArrowRight') seek(index+1);
  else if (e.key==='Home') seek(0);
  else if (e.key==='End') seek(last);
  else return;
  e.preventDefault();
});
document.addEventListener('visibilitychange',()=>{if(document.hidden) pause();});
window.addEventListener('resize',paint);
pause();
scenario(scenes.find(s=>s.name==='nominal') || scenes[0]);
</script>
</body>
</html>
"""


def main() -> None:
    """Write a standalone page with no external fonts, libraries or network requests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/super/traces.npz"))
    parser.add_argument("--out", type=Path, default=Path("outputs/super/viewer.html"))
    args = parser.parse_args()
    html = HTML.replace("__RECORDING__", payload(args.input))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
