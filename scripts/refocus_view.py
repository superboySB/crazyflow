"""Build a self-contained three-way replay of all visible detour starts."""

import argparse
import json
from pathlib import Path

import numpy as np

from scale_nav.data import load_benchmark
from scale_nav.geometry import heading, wrap
from scripts.summarize_refocus import CASES, SEEDS, model, record, reference
from scripts.summarize_room import ROOT, check, read


def replay(row, result):
    """Store positions, clockwise yaw and predicted targets in a fixed launch frame."""
    poses = np.asarray(row["poses"])
    start = poses[0, :2]
    rotation = heading(poses[0, 3])
    positions = (poses[:, :2] - start) @ rotation.T
    yaw = wrap(poses[0, 3] - poses[:, 3])
    track = np.column_stack((positions, yaw)).round(4).tolist()
    for point, pose, command in zip(track[:-1], poses[:-1], row["commands"], strict=True):
        # Each command predicts the goal from the pose before execution.
        goal = pose[:2] + heading(pose[3]) @ command["waypoint"]
        change = np.subtract(command["issued_action3"], command["base"])[:2]
        point.extend((rotation @ (goal - start)).round(4).tolist())
        point.append(int(np.linalg.norm(change) > 0.01))
    elapsed = row["elapsed_s"]
    check((len(track) - 2) / 4 <= elapsed <= (len(track) - 1) / 4, "Unexpected command period")
    return {
        "result": result,
        "duration": elapsed,
        "path": round(row["path_length_m"], 3),
        "points": track,
    }


def assemble(source, folders, jepa, bc, alternate=None):
    methods = ["short", jepa, bc, *(alternate or [])]
    check(len(set(methods)) == len(methods), "Duplicate policy prefix")
    ref = reference(False)
    report = read(ROOT / "reports/detours.json")
    tasks = {(t["scene_id"], t["episode_id"]): t for t in load_benchmark(source)["episodes"]}
    cases, bindings = [], {}
    text = None
    for index, case in enumerate(read(CASES)):
        if not ref["visible"][index]:
            continue
        task = tasks[case["scene"], case["episode"]]
        goal = np.array(task["goal_xyz"])[[0, 2]] * [1, -1]
        geometry = case["geometry"]
        samples = []
        for seed in SEEDS:
            flights = []
            for prefix in methods:
                policy = prefix + ("" if prefix == "short" and seed == 1 else str(seed))
                paths = [p / f"{case['id']}__{policy}.json" for p in folders]
                present = [p for p in paths if p.is_file()]
                check(len(present) == 1, f"Missing or duplicate flight {paths[0].name}")
                row = read(present[0])
                start, result, _ = record(row, False)
                binding = row["binding"]
                text = text or binding["text_sha256"]
                _, _, spec = model(prefix + str(seed), binding, report["assets"]["tof"], text)
                check(
                    start == report["starts"][index]
                    and row["cases_sha256"] == ref["cases"]
                    and row["policy"] == policy
                    and row["instruction"] == task["instruction"]
                    and spec["upper"] == ("metric_bc" if prefix in methods[2::2] else "metric_jepa")
                    and spec == bindings.setdefault(policy, spec),
                    f"Unpaired flight {present[0]}",
                )
                if prefix == "short":
                    check(
                        report["assets"]["checkpoints"].get(spec["checkpoint_sha256"])
                        == ["short-jepa", seed, spec["epoch"]]
                        and spec["fusion"] == "legacy",
                        "Wrong baseline",
                    )
                flights.append(replay(row, result))
            samples.append(flights)
        launch = row["poses"][0]
        target = heading(launch[3]) @ (goal - launch[:2])
        check(abs(np.linalg.norm(target) - geometry["direct_m"]) < 1e-4, "Wrong target")
        cases.append(
            {
                "id": case["id"],
                "instruction": task["instruction"],
                "goal": target.round(4).tolist(),
                "entry": geometry["entry_m"],
                "exit": geometry["exit_m"],
                "samples": samples,
            }
        )
    check(len(cases) == 25, "Expected 25 visible starts")
    modes = []
    expected = {"gsj": "slide", "gsb": "slide", "guj": "bearingfree", "gub": "bearingfree"}
    for i in range(1, len(methods), 2):
        pair = methods[i : i + 2]
        rules = {bindings[p + str(seed)]["fusion"] for p in pair for seed in SEEDS}
        check(len(rules) == 1, "JEPA and BC use different waypoint fusion rules")
        fusion = rules.pop()
        check(fusion not in modes, "Duplicate fusion rule")
        for prefix, original in zip(pair, (jepa, bc), strict=True):
            check(expected.get(prefix, fusion) == fusion, f"Wrong tracker for {prefix}")
            for seed in SEEDS:
                spec = bindings[original + str(seed)]
                check(
                    bindings[prefix + str(seed)] == dict(spec, fusion=fusion), "Changed checkpoint"
                )
        modes.append(fusion)
    return {"cases": cases, "methods": methods, "modes": modes}


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ScaleNav · 短程绕障回放</title>
<style>
:root{color-scheme:dark;--bg:#08141e;--panel:#10222f;--line:#263d49;--ink:#eef6fa;--muted:#a1b7c4;
--mint:#5be1c4;--red:#ff9478;--gold:#ffc26a;font:14px/1.5 "DejaVu Sans","PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--bg);font-variant-numeric:tabular-nums}
main{width:min(1280px,95%);margin:auto;padding:15px 0 8px}
header,.brand,.chooser,.group,.title,.stats,.controls,.legend,footer,.values,.row{display:flex;align-items:center}
header,.title,.controls,footer,.row{justify-content:space-between}
header{padding-bottom:14px;border-bottom:1px solid var(--line);gap:14px;flex-wrap:wrap}
.brand{font-size:19px;font-weight:700;gap:8px}
.brand svg{width:32px;stroke:var(--mint);stroke-width:1.8;fill:none}
.brand span{color:var(--mint)}
h1{font-size:17px;font-weight:500;margin:0 0 0 8px;border-left:1px solid #395060;padding-left:15px}
h2{margin:0;font-size:18px;letter-spacing:.2px}
.chooser,.group,.title,.stats,.controls,.legend,.row{gap:9px}
.chooser,.controls,.legend,.row,footer{flex-wrap:wrap}
.chooser,.legend,.stats,footer,.badge,.values,small,.status{font-size:12px}
button,select{color:var(--ink);background:var(--panel);border:1px solid #36515f;cursor:pointer;
font:inherit;border-radius:7px;height:34px;padding:0 11px}
button:hover,select:hover{border-color:var(--mint)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #a0ffe4;outline-offset:3px}
button[aria-pressed=true],#play{background:var(--mint);border-color:var(--mint);color:var(--bg);font-weight:700}
#seeds{gap:4px}
#seeds span{margin:0 6px}
#seeds button{padding:0;width:31px}
.icon{width:32px;padding:0;font-size:20px;line-height:1}
.row{margin:16px 0 12px}
#instruction{font-size:15px;line-height:1.7}
.stats,small,footer,.legend,.chooser,.values,.status{color:var(--muted)}
.stats b{font-weight:500;color:var(--ink)}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
article,.transport{background:var(--panel);border:1px solid var(--line);border-radius:13px;overflow:hidden}
.title, .status{padding:11px 16px}
h2{color:var(--color)}
small{font-weight:400;margin-left:8px;font-variant:small-caps}
.badge{font-weight:600;color:var(--red);padding:3px 9px;background:#392d30;border-radius:6px}
.badge.ok{color:var(--mint);background:#123e3e}
canvas{display:block;background:#0b1924;width:100%;height:clamp(260px,42vh,470px)}
.status{display:flex;justify-content:space-between;padding-bottom:5px;gap:8px}
.status span{color:var(--muted)}
.status .active{color:var(--gold)}
.track{display:block;width:calc(100% - 32px);height:7px;border:0;padding:0;margin:6px 16px;background:#263845;border-radius:2px;position:relative}
.track:hover{box-shadow:0 0 0 2px #526477}
.track i{position:absolute;height:100%;top:0;background:var(--gold)}
.track i:first-child{background:var(--color);opacity:.45}
.track i:last-child{top:-3px;height:13px;width:2px;background:#fff;box-shadow:0 0 0 1px #08141e60}
#caseId{font-size:11px;overflow-wrap:anywhere}
.values{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;padding:4px 16px 12px}
.values div+div{border-left:1px solid #294350;padding-left:14px}
.values b{display:block;font-size:16px;font-weight:500;color:var(--ink)}
.values b.active{color:var(--gold)}
.legend{justify-content:center;gap:10px 24px;padding:13px 0}
.legend>span{display:flex;align-items:center;gap:7px}
.legend svg{width:18px;height:16px;fill:none;stroke:#d5e5ef;stroke-width:1.6}
.legend input,input[type=range]{accent-color:var(--mint);cursor:pointer;vertical-align:middle}
.transport{padding:12px 18px}
.controls{flex-wrap:nowrap;gap:14px}
#play{min-width:88px}
#scrub{flex:1;min-width:70px;width:100%}
time{text-align:right;font-size:13px;min-width:112px}
footer{gap:4px;margin-top:12px}
.stats{flex-wrap:wrap}
@media(max-width:1000px){.cards{gap:8px}.title,.status,.values{padding-left:10px;padding-right:10px}
.values{gap:5px}.values div+div{padding-left:8px}.values b{font-size:14px}h2{font-size:15px}small{margin-left:4px;font-size:11px}}
@media(max-width:800px){main{max-width:540px}.cards{grid-template-columns:1fr}.transport{position:sticky;bottom:4px;z-index:2;
padding:10px;margin-top:8px;border-color:#36515f}.controls{gap:7px;flex-wrap:wrap}#scrub{flex-basis:100%;order:-1}
.legend{gap:6px 14px}.row{margin:10px 0}#instruction{font-size:14px}.chooser{width:100%;justify-content:space-between}
.title,.status,.values{padding-left:16px;padding-right:16px}canvas{height:320px}.values b{font-size:16px}
#play{min-width:72px}.controls select{padding:0 7px}.controls .group{gap:4px}.controls .icon{width:26px}}
@media(min-width:801px) and (max-height:750px){canvas{height:clamp(220px,calc(100vh - 430px),320px)}
.legend{padding:9px 0}footer{margin-top:8px}}
@media(max-width:420px){.controls{gap:5px}.controls select{font-size:12px;width:52px;padding:0 2px}
time{min-width:95px;font-size:11px}.transport{padding:8px 6px}#play{min-width:60px;font-size:12px;padding:0 4px}}
</style>
</head>
<body>
<main>
<header>
<div class="brand"><svg viewBox="0 0 36 36" aria-hidden="true"><path d="M3 25 14 6l5 12 12-4-10 16z"/><path d="m3 25 16-7 2 12M14 6l17 8"/><circle cx="19" cy="18" r="3.5" fill="#61e8ca" stroke="none"/></svg><div>Scale<span>Nav</span></div><h1>短程绕障回放</h1></div>
<div class="chooser">
<select id="mode" aria-label="切换航点更新方法"></select>
<div class="group"><button class="icon" id="prev" aria-label="上一例">‹</button>
<select id="case" aria-label="可辨认起点"></select><button class="icon" id="next" aria-label="下一例">›</button></div>
<div class="group" id="seeds"><span>训练种子</span><button>0</button><button>1</button><button>2</button></div>
</div>
</header>
<div class="row"><div id="instruction" lang="en"></div><div class="stats" id="stats"></div></div>
<div class="cards"></div>
<div class="legend">
<span>↑ 起飞方向 · 网格 1 m</span>
<span><svg viewBox="0 0 18 16"><circle cx="9" cy="8" r="4"/></svg>起点</span>
<span><svg viewBox="0 0 18 16"><circle cx="9" cy="8" r="6"/><circle cx="9" cy="8" r="2" fill="#eee"/></svg>参考终点</span>
<span><svg viewBox="0 0 18 16"><path fill="#d5e5ef" d="m9 2 6 12-6-3-6 3z"/></svg>机头朝向</span>
<span><svg viewBox="0 0 18 16"><path stroke="#ff9478" d="M3 3v10M3 8h12M15 3v10"/></svg>直线受阻首尾</span>
<span><svg viewBox="0 0 18 16"><path stroke="#ffc26a" stroke-width="4" d="M0 8h18"/></svg>ToF 干预</span>
<label><input type="checkbox" id="targets" checked> ◇ 世界系航点</label>
</div>
<div class="transport"><div class="controls">
<div class="group">
<button id="play">▶ 回放</button>
<button id="back" class="icon" aria-label="上一帧" title="上一帧（←）">‹</button>
<button id="forward" class="icon" aria-label="下一帧" title="下一帧（→）">›</button>
</div>
<input type="range" id="scrub" min="0" step="any" aria-label="同步时间轴">
<time></time><select id="speed" aria-label="播放倍速"><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>
</div></div>
<footer>
<span>25 起点 × 3 种子 · ◇ 为目标估计，侧移另用临时点 · 终点与受阻投影仅供复核</span>
<span id="caseId"></span>
</footer>
</main>
<script>
"use strict";
const data = __DATA__;

const $ = selector => document.querySelector(selector);
const cases = data.cases;
const colors = ["#b9adff","#5be1c4","#70bffa"];
const results = {S:"成功", F:"停错位置", T:"超时", C:"碰撞"};
const mode = $("#mode");
const names = {slide:"重定位", bearingfree:"分开更新"};
const options = {slide:"重定位 · 联合更新", bearingfree:"方位与距离分开更新 · 放宽距离下限"};
const requested = new URLSearchParams(location.search).get("mode");
data.modes.forEach(rule => mode.add(new Option(options[rule] || rule, rule)));
mode.hidden = data.modes.length === 1;
mode.selectedIndex = Math.max(0,data.modes.indexOf(requested));
const totals = data.methods.map((name,i) => {
  const successes = cases.flatMap(c => c.samples).filter(t => t[i].result === "S").length;
  return name+" · "+successes+"/"+(cases.length*3);
});
const cards = colors.map(color => {
  const card = document.createElement("article");
  card.style.setProperty("--color", color);
  card.innerHTML =
    '<div class="title"><h2></h2><span class="badge"></span></div>'+
    '<canvas role="img" aria-label="俯视轨迹与航点"></canvas>'+
    '<div class="status"><div></div><span></span></div>'+
    '<button class="track" title="橙色代表 ToF 干预，点击可同步定位" aria-label="ToF 干预时间条，回车跳到中点"></button>'+
    '<div class="values"><div>距终点<b></b></div><div title="预测航点与参考终点的平面距离">航点误差<b></b></div>'+
    '<div title="已执行的水平指令与基础指令相差超过 1 cm 的步数">干预步数<b></b></div></div>';
  card.querySelector(".track").onclick = e => {
    const box = e.currentTarget.getBoundingClientRect();
    pause();
    seek(duration*(e.detail ? (e.clientX-box.left)/box.width : .5));
  };
  $(".cards").append(card);
  return card;
});
const chooser = $("#case");
const scrub = $("#scrub");
const seedButtons = [...document.querySelectorAll("#seeds button")];
const two = n => String(n).padStart(2,"0");
cases.forEach((c,i) => {
  const tag = c.id.split("-")[0];
  chooser.add(new Option(two(i+1)+" / 25　"+tag, i));
});
let sample, seed, trio, duration, bounds, time=0, animation=0, lastTime;
function select(i, s, position) {
  pause();
  chooser.selectedIndex = (i + cases.length) % cases.length;
  sample = cases[chooser.selectedIndex];
  seed = s;
  seedButtons.forEach((btn,i) => btn.setAttribute("aria-pressed", i === seed));
  const variant = names[mode.value] || mode.value;
  const labels = ["短程 JEPA", variant+" JEPA", variant+" BC"];
  const offset = 2*mode.selectedIndex;
  const indices = [0,offset+1,offset+2];
  trio = indices.map(index => sample.samples[s][index]);
  duration = Math.max(...trio.map(r => r.duration));
  scrub.max = duration;
  $("#instruction").textContent = sample.instruction;
  $("#caseId").textContent = sample.id;
  $("#stats").textContent = "直线 "+Math.hypot(...sample.goal).toFixed(2)+" m　·　首次受阻 "+
      sample.entry.toFixed(2)+" m　·　最后离开 "+sample.exit.toFixed(2)+" m";
  const points = [sample.goal];
  trio.forEach((r,i) => {
    const title = cards[i].querySelector("h2");
    title.textContent = labels[i];
    const id = document.createElement("small");
    id.textContent = totals[indices[i]];
    id.title = "全部可辨起点及种子的成功数";
    title.append(id);
    const badge = cards[i].querySelector(".badge");
    badge.classList.toggle("ok", r.result === "S");
    badge.textContent = results[r.result];
    const track = cards[i].querySelector(".track");
    track.replaceChildren();
    const band = (start, end) => {
      const mark = document.createElement("i");
      mark.style.left = 100*start/duration+"%";
      if (end !== undefined) mark.style.width = 100*(end-start)/duration+"%";
      track.append(mark);
    };
    band(0,r.duration);
    r.points.forEach((p,j) => {
      if (p[5]) band(j/4,Math.min(r.duration,(j+1)/4));
    });
    band(0);
  });
  // Keep a fixed scale and origin when switching between tracking rules.
  sample.samples[s].forEach(r => {
    r.points.forEach(p => {
      points.push(p);
      if (p.length > 3) points.push(p.slice(3,5));
    });
  });
  const f = points.map(p => p[0]), r = points.map(p => p[1]);
  bounds = [Math.min(...f),Math.max(...f),Math.min(...r),Math.max(...r)];
  const url = new URL(location.href);
  url.hash = (chooser.selectedIndex+1)+"-"+seed;
  if (mode.selectedIndex) url.searchParams.set("mode", mode.value);
  else url.searchParams.delete("mode");
  if (url.href !== location.href) history.replaceState(null,"",url.href);
  seek(position ?? duration);
}
function draw(card, row, color) {
  const canvas = card.querySelector("canvas"), ctx = canvas.getContext("2d");
  const w = canvas.clientWidth, h = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
    canvas.width = Math.round(w*dpr);
    canvas.height = Math.round(h*dpr);
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,w,h);
  const [f0,f1,r0,r1] = bounds;
  const scale = Math.min((w-58)/Math.max(1,r1-r0), (h-60)/Math.max(1,f1-f0));
  const x = w/2 - (r1+r0)*scale/2, y = h/2 + (f1+f0)*scale/2;
  const project = p => [x+p[1]*scale, y-p[0]*scale];
  function line(points, stroke, width=1, dash=[], fill=null) {
    ctx.beginPath();
    points.forEach(([a,b],i) => i ? ctx.lineTo(a,b) : ctx.moveTo(a,b));
    ctx.strokeStyle=stroke;
    ctx.lineJoin="round";
    ctx.lineCap="round";
    ctx.lineWidth=width;
    ctx.setLineDash(dash);
    if (fill) { ctx.fillStyle=fill; ctx.fill(); }
    ctx.stroke();
  }
  function circle([cx,cy], radius, stroke, fill="#0b1924") {
    ctx.beginPath();
    ctx.arc(cx,cy,radius,0,2*Math.PI);
    ctx.setLineDash([]);
    ctx.lineWidth=1.7;
    ctx.strokeStyle=stroke;
    ctx.fillStyle=fill;
    ctx.fill();
    ctx.stroke();
  }
  for (let a=x%scale; a<w; a+=scale) line([[a,0],[a,h]],"#1b3140");
  for (let b=y%scale; b<h; b+=scale) line([[0,b],[w,b]],"#1b3140");
  const goal = project(sample.goal), origin = [x,y];
  line([origin,goal],"#668497",1.2,[4,6]);
  // Show only the first and last direct-line obstruction crossings.
  const length = Math.hypot(...sample.goal);
  const unit = sample.goal.map(d => d/length);
  const ends = [sample.entry,sample.exit].map(d => project(unit.map(v => v*d)));
  line(ends,"#ff9478",2,[3,4]);
  for (const [a,b] of ends) {
    const dx = 7*unit[0], dy=7*unit[1];
    line([[a-dx,b-dy],[a+dx,b+dy]],"#ff9478",2.5);
  }
  const track = row.points;
  const done = time >= row.duration;
  const n = track.length-1, k = done ? n : Math.floor(time*4);
  const p = track[k], trail = track.slice(0,k+1).map(project);
  const guarded = !done && p[5], active = "#ffc26a";
  line(trail, color,3.7);
  for(let j=0;j<k;j++) {
    if(track[j][5]) line([trail[j],trail[j+1]],active,3.7);
  }
  circle(origin,4,"#dbeef6");
  circle(goal,8,"#effbff");
  circle(goal,2.7,"#effbff","#effbff");
  const pos = trail[k], predicted = track.slice(0,Math.min(k+1,n)).map(m => m.slice(3,5));
  const target = predicted.at(-1);
  if ($("#targets").checked && target) {
    const updates = predicted.map(project), [a,b] = updates.at(-1);
    line(updates,color+"a0",1.3);
    for (const [u,v] of updates) {
      ctx.fillStyle=color+"90";
      ctx.fillRect(u-1.4,v-1.4,2.8,2.8);
    }
    if(!done) line([pos,[a,b]],color+"ba",1.5,[4,5]);
    line([[a,b-7],[a+7,b],[a,b+7],[a-7,b],[a,b-7]],color,2,[],"#0b1924a0");
  }
  ctx.save();
  ctx.translate(...pos);
  ctx.rotate(p[2]);
  if (guarded) circle([0,0],15,active,"#ffc26a22");
  line([[0,-11],[8,8],[0,4],[-8,8],[0,-11]],"#08141e",1.5,[],guarded?active:color);
  ctx.restore();

  const distance = point => Math.hypot(point[0]-sample.goal[0],point[1]-sample.goal[1]).toFixed(2)+" m";
  const [range, error, count] = card.querySelectorAll(".values b");
  range.textContent = distance(p);
  error.textContent = target ? distance(target) : "—";
  count.textContent = track.slice(0,k).reduce((s,m) => s+m[5],0)+" / "+k;
  count.classList.toggle("active",!!guarded);
  card.querySelector(".status div").textContent = "全程 "+row.duration.toFixed(2)+" s　·　"+row.path.toFixed(2)+" m";
  const status = card.querySelector(".status span");
  status.textContent = done ? "已结束" : guarded ? "ToF 干预" : "执行基础指令";
  status.classList.toggle("active", !!guarded);
  card.querySelector(".track i:last-child").style.left = 100*time/duration+"%";
}
function seek(value) {
  time = Math.max(0, Math.min(value,duration));
  scrub.value = time;
  $("time").textContent = time.toFixed(2)+" / "+duration.toFixed(2)+" s";
  trio.forEach((row,i) => draw(cards[i], row, colors[i]));
  $("#play").textContent = animation ? "Ⅱ 暂停" : time >= duration ? "▶ 回放" : "▶ 播放";
}
function pause() {
  cancelAnimationFrame(animation);
  animation = 0;
}
function tick(now) {
  const next = time + Math.max(0,now-lastTime)/1000 * Number($("#speed").value);
  lastTime = now;
  if (next >= duration) pause();
  else animation = requestAnimationFrame(tick);
  seek(next);
}
function play() {
  if (animation) { pause(); seek(time); return; }
  lastTime = performance.now();
  animation = requestAnimationFrame(tick);
  seek(time >= duration ? 0 : time);
}
function frame(step) {
  pause();
  seek((step > 0 ? Math.floor(time*4)+1 : Math.ceil(time*4)-1)/4);
}
$("#prev").onclick = () => select(chooser.selectedIndex-1,seed);
$("#next").onclick = () => select(chooser.selectedIndex+1,seed);
chooser.onchange = () => select(chooser.selectedIndex,seed);
mode.onchange = () => select(chooser.selectedIndex,seed,time < duration ? time : undefined);
seedButtons.forEach((button,i) => button.onclick = () => select(chooser.selectedIndex,i));
$("#play").onclick = play;
$("#back").onclick = () => frame(-1);
$("#forward").onclick = () => frame(1);
scrub.oninput = () => {pause(); seek(Number(scrub.value));};
$("#targets").onchange = () => seek(time);
window.addEventListener("resize",() => seek(time));
document.addEventListener("keydown",e => {
  if (e.target.matches("select") || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.key==="ArrowLeft" || e.key==="ArrowRight") frame(e.key==="ArrowLeft" ? -1 : 1);
  else if (e.code==="Space" && !e.target.matches("button,input")) play();
  else return;
  e.preventDefault();
});
const initial = /^#([1-9]|1\d|2[0-5])-([012])$/.exec(location.hash);
select(initial ? Number(initial[1])-1 : 2, initial ? Number(initial[2]) : 0);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--flights", nargs="+", type=Path, required=True)
    parser.add_argument("--jepa", default="gsj")
    parser.add_argument("--bc", default="gsb")
    parser.add_argument(
        "--alternate",
        nargs=2,
        metavar=("JEPA", "BC"),
        help="Second tracker with the same weights, e.g. guj gub",
    )
    parser.add_argument("--output", type=Path, default=Path("/nav/runs/refocus/refocus.html"))
    args = parser.parse_args()
    data = assemble(args.source, args.flights, args.jepa, args.bc, args.alternate)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = PAGE.replace("__DATA__", raw.replace("<", r"\u003c"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    print(f"{args.output}: {len(data['cases'])} starts × 3 seeds × {len(data['methods'])} policies")


if __name__ == "__main__":
    main()
