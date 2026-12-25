"""Export offline JEPA and BC replays from paired seed-0 generalization runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from aer.language import prompts
from aer.task import HZ, STEPS

LAYOUTS = {
    "pillar": "居中窄柱",
    "islands": "错位孤岛",
    "gate": "偏置门隙",
    "funnel": "双侧收窄",
    "switchback": "三道折返",
    "splitter": "门后分流",
}
FIELDS = ("scene", "initial", "goal", "instruction", "command")


def _read(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        d = {name: archive[name] for name in (*FIELDS, "state", "length", "outcome")}
    n, ticks, _ = d["state"].shape
    scene, ids, length = d["scene"], d["command"], d["length"]
    if (
        n < 2
        or n % 2
        or scene.shape not in ((n, 18), (n, 23), (n, 28))
        or d["state"].shape != (n, ticks, 12)
        or d["initial"].shape != (n, 12)
        or d["goal"].shape != (n, 3)
        or any(d[k].shape != (n,) for k in ("instruction", "command", "outcome", "length"))
        or not np.issubdtype(length.dtype, np.integer)
        or not np.all((length > 0) & (length < ticks))
        or not np.isin(d["outcome"], list("SCFT")).all()
        or not np.allclose(d["state"][:, 0], d["initial"], atol=2e-5)
    ):
        raise ValueError(f"Invalid flight data in {path}")
    for name in ("scene", "initial"):
        if not np.array_equal(d[name][::2], d[name][1::2]):
            raise ValueError(f"Unpaired {name} in {path}")
    red = np.arange(n) % 2 == 0
    if (
        not np.array_equal(ids, d["instruction"])
        or not np.issubdtype(ids.dtype, np.integer)
        or not np.all((ids >= 0) & (ids < len(prompts())))
        or not np.array_equal(ids % 2, ~red)
        or not np.array_equal(ids[::2] + 1, ids[1::2])
        or not np.allclose(d["goal"][:, 1], np.where(red == scene[:, 7], scene[:, 3], scene[:, 4]))
    ):
        raise ValueError(f"Expected normal paired red and blue instructions in {path}")
    return d


def _layout(root: Path, name: str) -> dict:
    runs = [_read(root / f"{model}-{name}-normal.npz") for model in ("jepa", "bc")]
    a, b = runs
    for field in FIELDS:
        if not np.array_equal(a[field], b[field]):
            raise ValueError(f"{name}: mismatched {field} between policies")
    if a["state"].shape != b["state"].shape:
        raise ValueError(f"{name}: mismatched time limits")
    scores = []
    for run in runs:
        code = run["outcome"]
        counts = {c: int((code == c).sum()) for c in "SCFT"}
        counts["both"] = int((code == "S").reshape(-1, 2).all(1).sum())
        scores.append(counts)

    # A complete room requires success for both policies under both commands.
    complete = ((a["outcome"] == "S") & (b["outcome"] == "S")).reshape(-1, 2).all(1)
    selected = [0, *np.flatnonzero(~complete)[:1], *np.flatnonzero(complete)[:1]]
    rooms = []
    for pair in dict.fromkeys(map(int, selected)):
        flights = []
        for i in (2 * pair, 2 * pair + 1):
            tracks = []
            for run in runs:
                pose = run["state"][i, : run["length"][i] + 1, :3]
                tracks.append(
                    dict(code=str(run["outcome"][i]), xyz=pose.astype(float).round(5).tolist())
                )
            flights.append(
                dict(goal=a["goal"][i].tolist(), prompt=prompts()[a["command"][i]], tracks=tracks)
            )
        rooms.append(dict(id=pair, scene=a["scene"][2 * pair].tolist(), flights=flights))
    return dict(
        name=name,
        label=LAYOUTS[name],
        n=len(a["scene"]),
        limit=a["state"].shape[1] - 1,
        scores=scores,
        rooms=rooms,
    )


def gallery(root: Path, out: Path) -> None:
    """Write a portable HTML with complete scores and at most three rooms per layout."""
    if out.suffix.lower() != ".html":
        raise ValueError("Expected an .html output")
    found = {
        p.stem.removeprefix("jepa-").removesuffix("-normal") for p in root.glob("jepa-*-normal.npz")
    }
    layouts = [_layout(root, name) for name in LAYOUTS if name in found]
    if not layouts:
        raise ValueError(f"No generalization runs in {root}")
    data = json.dumps(
        dict(hz=HZ, steps=STEPS, layouts=layouts), allow_nan=False, separators=(",", ":")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML.replace("__DATA__", data), encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Aer-JEPA · 跨场景飞行对照</title>
<style>
:root{color-scheme:dark;--ink:#ecf4ff;--dim:#9bb0c5;--edge:#273b50;--mint:#62f0cc}
*{box-sizing:border-box}
body{background:#080f1a;color:var(--ink);margin:0;font:14px/1.5 "Segoe UI","PingFang SC",
 "Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1210px;padding:18px 24px;margin:auto}
header,.row,.flex,button{display:flex;align-items:center;gap:10px}
header,.row{justify-content:space-between}
h1,h2{margin:0;font-size:17px}h1{font-size:21px}
h1 span{color:var(--mint);margin-right:13px}
small,footer,th{color:var(--dim);font-size:13px;font-weight:400}
button,.panel{border:1px solid var(--edge);background:#101d2b;border-radius:12px}
button{font:inherit;color:#b8c9dc;padding:7px 12px;cursor:pointer;font-weight:600;
 justify-content:center;border-radius:8px;white-space:nowrap}
button:hover{background:#1d3245}
button[aria-pressed=true]{color:var(--mint);border-color:#56cdb6;background:#123337}
#layouts{display:grid;grid-template-columns:repeat(6,1fr);gap:9px;margin:17px 0}
#layouts button{padding:10px 4px;justify-content:flex-start;padding-left:12px;text-align:left}
#layouts svg{width:44px;height:48px}
#layouts small{display:block;font:12px monospace;margin-top:3px}
nav{margin-bottom:14px;flex-wrap:wrap}
#rooms{gap:6px;flex-wrap:wrap}
#rooms button{padding:6px 10px;font-weight:500;font-size:13px}
#red[aria-pressed=true]{background:#392532;border-color:#ff827f;color:#ff9793}
#blue[aria-pressed=true]{background:#142e4e;border-color:#6bbaff;color:#90cbff}
.grid{display:grid;grid-template-columns:1.13fr 1fr;gap:14px}
.panel{min-width:0;padding:16px 19px;display:flex;flex-direction:column;gap:10px}
#plan{width:100%;height:385px;background:#091522;border-radius:9px;flex:auto}
#play{background:var(--mint);color:#073029;border:none;min-width:76px}
#seek{accent-color:var(--mint);flex:1;min-width:32px;cursor:pointer}
#time{font:13px monospace;white-space:nowrap}
#speed{min-width:55px}
#prompt{font-size:15px;color:#dae8fb}
table{text-align:right;border-collapse:collapse;width:100%}
th,td{padding:7px 1px}
td{border-top:1px solid var(--edge)}
th:first-child,td:first-child{text-align:left}
#totals{margin-top:auto;border-top:1px solid var(--edge);padding-top:14px}
.rate b{font-size:17px}
#rates{display:flex;gap:10px;margin:10px 0 6px}
.rate{flex:1;background:#091522;padding:8px 12px;border-radius:7px}
.bar{height:4px;background:#233749;margin-top:7px;border-radius:2px;overflow:hidden}
.bar div{height:100%}
.J,.S{color:var(--mint)}.B{color:#c6acff}.C{color:#ff9089}.F,.T{color:#ffca77}
footer{line-height:1.8;margin:12px 0 0;font-size:12px}
@media(max-width:1010px){
 #layouts{grid-template-columns:repeat(3,1fr)}
 .grid{grid-template-columns:1fr}.panel{padding:13px 15px}
 #plan{height:420px}
}
@media(max-width:610px){
 main{padding:13px 10px}h1{font-size:17px}
 header{align-items:flex-start;flex-direction:column;gap:3px}
 #layouts{gap:5px;margin:10px 0}#layouts button{font-size:13px;gap:3px;padding:6px}
 #layouts svg{width:25%;height:36px}#layouts small{font-size:10px}
 .flex{gap:6px}.panel{padding:12px}#plan{height:365px}
 #controls{flex-wrap:wrap}#seek{order:-1;flex-basis:100%;margin-bottom:8px}
 #time{margin-left:auto}td,th,small{font-size:12px}#rooms button{padding:5px 7px}
 .rate b{font-size:15px}.rate{padding:6px 9px}
}
</style>
<main>
<header><h1><span>Aer-JEPA</span>跨场景飞行对照</h1>
 <small>Crazyflow　/　已发布纠偏 JEPA 与匹配 BC　/　种子 0</small></header>
<div id="layouts"></div>
<nav class="row">
 <div class="flex" id="rooms"></div>
 <div class="flex"><small>指令</small><button id="red">飞向红门</button>
 <button id="blue">飞向蓝门</button></div>
</nav>
<div class="grid">
 <section class="panel">
  <div class="row"><h2>飞行轨迹</h2>
   <small><b class="J">━ JEPA</b>　　 <b class="B">┄ BC</b>　 · 　1 m 网格</small>
  </div>
  <svg id="plan" viewBox="0 0 470 424" role="img" aria-label="等比例房间俯视图"></svg>
  <div class="flex" id="controls">
   <button id="play">▶ 播放</button><button id="reset" aria-label="回到起点">↺</button>
   <input id="seek" type="range" min="0" step="1" aria-label="回放时间">
   <span id="time"></span><button id="speed" aria-label="切换倍速">1×</button>
  </div>
 </section>
 <section class="panel">
  <div class="row"><h2>本次飞行</h2><small id="deadline"></small></div>
  <div id="prompt"></div>
  <table>
   <thead><tr><th>模型</th><th>当前高度</th><th>终点误差</th><th>用时</th><th>终态</th></tr></thead>
   <tbody id="traces"></tbody>
  </table>
  <div id="totals">
   <div class="row"><h2 id="title"></h2><small id="size"></small></div>
   <div id="rates"></div>
   <table>
    <thead><tr><th>模型</th><th>成功</th><th>双门成功</th><th>碰撞</th><th>超时</th><th>误停</th></tr>
    </thead><tbody id="scores"></tbody>
   </table>
  </div>
  <small>双门成功按房间计，要求两条指令均成功。其余各项按飞行次数计。</small>
 </section>
</div>
<footer>同一布局展示 0 号房、首个有失败的房间和首个两模型四次全成功的房间，重复编号只列一次。
统计覆盖该布局的全部测试。<br>
轨迹按 20 Hz 记录。淡线为后续路径，圆圈为目标停靠区。红点表示碰撞，黄点表示超时或误停。
终点误差为三维距离。
空格播放或暂停，方向键逐帧查看。</footer>
</main>
<script>
"use strict";
const {hz,steps,layouts}=__DATA__;
const $=id=>document.getElementById(id);
const mark=(node,active)=>node.setAttribute("aria-pressed",String(Boolean(active)));
const colors=["#62f0cc","#c6acff"], doors=["#ff8681","#71bcff"];
const result={S:"成功",C:"碰撞",F:"误停",T:"超时"};
const model=i=>i?'<b class="B">BC</b>':'<b class="J">JEPA</b>';
const sec=t=>(t/hz).toFixed(2)+" s";
let layout,room,flight,tick=0,end=0,playing=0,start=0,speed=1;

function plan(scene,mini=false){
 // Forward is up, positive y is left. Scale all lengths by the same pixels per metre.
 const [front,half,,left,right,width,,redLeft]=scene;
 const scale=Math.min(434/(2*half),372/(front+1));
 const x=y=>235-scale*y,y=x=>217+scale*((front-1)/2-x);
 const point=([a,b])=>x(b)+","+y(a);
 const w=2*half*scale,h=(front+1)*scale;
 let svg=`<rect x="${x(half)}" y="${y(front)}" width="${w}" height="${h}"
    fill="#0b1927" stroke="#51697d" stroke-width="${mini?13:2}"/>`;
 if(!mini){
  for(let j=Math.ceil(-half);j<half;j++)
   svg+=`<path stroke="#203242" d="M${x(j)} ${y(front)}v${h}"/>`;
  for(let j=0;j<front;j++)
   svg+=`<path stroke="#203242" d="M${x(half)} ${y(j)}h${w}"/>`;
 }
 [redLeft?left:right,redLeft?right:left].forEach((center,i)=>{
  svg+=`<path stroke="${doors[i]}" stroke-width="${mini?25:8}"
   d="M${x(center+width/2)} ${y(front)}h${width*scale}"/>`;
  if(!mini)svg+=`<text x="${x(center)}" y="${y(front)-11}" text-anchor="middle"
   font-size="15" fill="${doors[i]}">${i?"蓝门":"红门"}</text>`;
 });
 for(const k of [8,18,23]){
  const [a,b,hx,hy,height]=scene.slice(k,k+5);
  if(!height)continue;
  svg+=`<rect x="${x(b+hy)}" y="${y(a+hx)}" width="${2*hy*scale}" height="${2*hx*scale}"
   fill="${mini?"#d8ab69":"#72553a"}" stroke="#f2bd79" rx="2"/>`;
 }
 if(mini)return `<svg viewBox="0 0 470 424">${svg}</svg>`;
 const [a,b]=flight.goal;
 svg+=`<circle cx="${x(b)}" cy="${y(a)}" r="${.45*scale}" stroke="${doors[flight.lane]}"
   fill="${doors[flight.lane]}" fill-opacity=".18" stroke-width="2" stroke-dasharray="5 3"/>`;
 let tips="";
 flight.tracks.forEach((track,i)=>{
  track.path=track.xyz.map(point);
  svg+=`<g stroke="${colors[i]}" stroke-width="${i?3:5}" fill="none" stroke-linejoin="round"
    stroke-dasharray="${i?'7 4':'none'}">
   <polyline points="${track.path.join(' ')}" opacity=".28"/><polyline id="line${i}"/></g>`;
  tips+=`<g id="tip${i}" fill="${colors[i]}" stroke="#081521" stroke-width="2">
   <circle r="${i?5:9}"/></g>`;
 });
 $("plan").innerHTML=svg+tips;
}

function chooseLayout(index){
 layout=layouts[index];
 [...$("layouts").children].forEach((b,i)=>mark(b,index===i));
 $("title").textContent=layout.label+" · 全组成功率";
 $("size").textContent=`${layout.n/2} 间房 · 每模型 ${layout.n} 次`;
 $("deadline").textContent=layout.limit===steps ? "评测时限 "+sec(steps)
  : "诊断时限 "+sec(layout.limit)+" · 原时限 "+sec(steps);
 $("scores").innerHTML=layout.scores.map((s,i)=>`<tr><td>${model(i)}</td><td>${s.S}</td>
  <td>${s.both}/${layout.n/2}</td><td>${s.C}</td><td>${s.T}</td><td>${s.F}</td></tr>`).join("");
 $("rates").innerHTML=layout.scores.map((s,i)=>{
  const rate=100*s.S/layout.n;
  return `<div class="rate"><div class="row">${model(i)}<b>${rate.toFixed(2)}%</b></div>
   <div class="bar"><div style="background:${colors[i]};width:${rate}%"></div></div></div>`;
 }).join("");
 $("rooms").innerHTML="";
 for(const r of layout.rooms){
  const fail=r.flights.findIndex(f=>f.tracks.some(t=>t.code!=="S"));
  const b=document.createElement("button");
  b.textContent=`#${r.id} · ${fail<0?"全成功":"有失败"}`;
  b.onclick=()=>select(r,Math.max(0,fail));
  $("rooms").append(b);
 }
 $("rooms").firstChild.click();
}

function select(r,lane){
 pause();
 room=r;
 flight=r.flights[lane];
 flight.lane=lane;
 [...$("rooms").children].forEach((b,i)=>mark(b,layout.rooms[i]===r));
 mark($("red"),!lane);mark($("blue"),lane);
 $("prompt").textContent="“"+flight.prompt+"”";
 $("traces").innerHTML=flight.tracks.map(({code,xyz},i)=>{
  const dist=Math.hypot(...xyz.at(-1).map((v,k)=>v-flight.goal[k]));
  return `<tr><td>${model(i)}</td><td id="z${i}"></td><td>${dist.toFixed(2)} m</td>
   <td>${sec(xyz.length-1)}</td><td class="${code}">${result[code]}</td></tr>`;
 }).join("");
 end=Math.max(...flight.tracks.map(t=>t.xyz.length-1));
 $("seek").max=end;
 plan(r.scene);
 seek(0);
}
function seek(t){
 tick=Math.max(0,Math.min(t,end));
 $("seek").value=tick;
 $("time").textContent=sec(tick)+" / "+sec(end);
 flight.tracks.forEach(({code,path,xyz},i)=>{
  const k=Math.min(tick,path.length-1),finished=k===path.length-1;
  $("line"+i).setAttribute("points",path.slice(0,k+1).join(" "));
  const tip=$("tip"+i);
  tip.setAttribute("transform",`translate(${path[k]})`);
  const terminal={S:colors[i],C:"#ff6568",F:"#ffca77",T:"#ffca77"};
  tip.style.fill=finished?terminal[code]:colors[i];
  $("z"+i).textContent=xyz[k][2].toFixed(2)+" m";
 });
 $("play").textContent=playing?"Ⅱ 暂停":tick===end?"↺ 重播":"▶ 播放";
}
function pause(){
 cancelAnimationFrame(playing);
 playing=0;
}
function advance(now){
 const dt=1000/(hz*speed),steps=Math.floor((now-start)/dt);
 if(steps>0){seek(tick+steps);start+=steps*dt}
 if(tick>=end){pause();seek(end)}
 else playing=requestAnimationFrame(advance);
}
$("play").onclick=()=>{
 if(playing)pause();
 else{
  if(tick===end)seek(0);
  start=performance.now();
  playing=requestAnimationFrame(advance);
 }
 seek(tick);
};
$("red").onclick=()=>select(room,0);
$("blue").onclick=()=>select(room,1);
$("seek").oninput=e=>{pause();seek(+e.target.value)};
$("reset").onclick=()=>{pause();seek(0)};
$("speed").onclick=()=>{
 speed=speed===2 ? .5 : speed*2;
 $("speed").textContent=speed+"×";
};
document.addEventListener("keydown",e=>{
 if(e.key===" "){e.preventDefault();$("play").click()}
 if(["ArrowLeft","ArrowRight"].includes(e.key)){
  e.preventDefault();pause();seek(tick+(e.key==="ArrowLeft"?-1:1));
 }
});
layouts.forEach((group,i)=>{
 const b=document.createElement("button");
 b.innerHTML=plan(group.rooms[0].scene,true)+`<span>${group.label}<small>${group.name}</small></span>`;
 b.onclick=()=>chooseLayout(i);
 $("layouts").append(b);
});
chooseLayout(0);
</script>
</html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    gallery(args.root, args.out)
