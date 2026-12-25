"""Build an offline, paired flight explorer from the complete ScaleNav evaluation."""

from __future__ import annotations

import argparse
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


def _flight(path: Path) -> list:
    row = json.loads(path.read_bytes())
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
    rooms, cases = {}, []
    expected = {prefix + str(s) for pair in PAIRS for prefix in pair for s in SEEDS}
    for dataset in ("blocked", "standard"):
        folder = root / dataset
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
                            [_flight(folder / f"{key}__{prefix}{s}.json") for prefix in pair]
                            for s in SEEDS
                        ]
                        for pair in PAIRS
                    ],
                )
            )
        print(dataset, len(panel["tasks"]), "starts verified", flush=True)
    return dict(rooms=rooms, cases=cases)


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
  step="any">
  <output id="time"></output></div>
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
const {rooms,cases} = JSON.parse($("records").textContent);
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
    const n=done?xy.length:Math.max(2,Math.min(xy.length-2,2+2*Math.floor(sec*4)));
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
function draw(){
  if(!chosen)return;
  const sec=+$("slider").value;
  $("time").textContent=sec.toFixed(2)+" / "+until.toFixed(2)+" s";
  $("maps").classList.toggle("overlay",overlay);$("right").hidden=overlay;
  paint($("left"),overlay?[0,1]:[0],sec);
  if(!overlay)paint($("right"),[1],sec);
}
function pause(){clearInterval(clock);clock=0;$("play").textContent="回放"}
$("play").onclick=()=>{
  if(clock){pause();return}
  const slider=$("slider");if(+slider.value>=until-.00001)slider.value=0;
  const start=performance.now()-slider.value*1000;
  $("play").textContent="暂停";draw();
  clock=setInterval(()=>{
    const sec=(performance.now()-start)/1000;
    slider.value=Math.min(sec,until);draw();
    if(sec>=until)pause();
  },60);
};
$("slider").oninput=()=>{pause();draw()};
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
