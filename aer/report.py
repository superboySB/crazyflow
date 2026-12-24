"""Export a self-contained Chinese flight comparison from three matched evaluation archives.

Use normal or unseen-language traces. The optional camera re-renders only the main policy's
recorded decision poses, retaining the original 96 x 64 resolution with lossless WebP.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np

from aer.language import prompts
from aer.task import HZ


def _load(path: Path) -> dict[str, np.ndarray]:
    """Check the full evaluation set before extracting any demonstration rooms."""
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        mode = json.loads(sidecar.read_text()).get("mode", "normal")
        if mode not in ("normal", "unseen"):
            raise ValueError(f"{path}: expected normal or unseen observations, got {mode}")
    keys = ("scene", "initial", "goal", "instruction", "state", "stop", "length", "outcome")
    with np.load(path, allow_pickle=False) as log:
        data = {key: log[key] for key in keys}
        data["command"] = log["command"] if "command" in log else data["instruction"]
    n, steps = data["stop"].shape
    scene, command, length = data["scene"], data["command"], data["length"]
    if n < 2 or n % 2 or scene.shape not in ((n, 18), (n, 23)):
        raise ValueError(f"{path}: expected paired 18- or 23-field scenes")
    if (
        data["state"].shape != (n, steps + 1, 12)
        or data["initial"].shape != (n, 12)
        or data["goal"].shape != (n, 3)
        or any(data[key].shape != (n,) for key in ("instruction", "command", "length", "outcome"))
        or not np.issubdtype(length.dtype, np.integer)
        or not np.all((length > 0) & (length <= steps))
        or not np.isin(data["outcome"], list("SCFT")).all()
        or not np.allclose(data["state"][:, 0], data["initial"], atol=2e-5)
    ):
        raise ValueError(f"{path}: invalid evaluation record")
    for key in ("scene", "initial"):
        if not np.array_equal(data[key][::2], data[key][1::2]):
            raise ValueError(f"{path}: unpaired {key}")
    red = np.arange(n) % 2 == 0
    goal_y = np.where(red == scene[:, 7].astype(bool), scene[:, 3], scene[:, 4])
    if (
        not np.allclose(goal_y, data["goal"][:, 1])
        or not np.issubdtype(command.dtype, np.integer)
        or not np.all((command >= 0) & (command < len(prompts())))
        or not np.array_equal(command % 2, ~red)
        or not np.array_equal(command[::2] + 1, command[1::2])
    ):
        raise ValueError(f"{path}: expected matching red and blue door commands")
    return data


def _images(scene: np.ndarray, states: np.ndarray, device: str) -> list[str]:
    import torch
    from PIL import Image

    from aer.render import render

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    room = torch.as_tensor(scene, device=device, dtype=torch.float32)
    frames = []
    for batch in torch.as_tensor(states, device=device, dtype=torch.float32).split(64):
        rgb = render(room.expand(len(batch), -1), batch).permute(0, 2, 3, 1).cpu().numpy()
        for pixels in rgb:
            buffer = io.BytesIO()
            Image.fromarray(pixels).save(buffer, "WEBP", lossless=True, method=2)
            frames.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
    return frames


def _episode(runs: list[dict[str, np.ndarray]], i: int, camera: bool, device: str) -> dict:
    main = runs[0]
    tracks = []
    for run in runs:
        state = run["state"][i, : run["length"][i] + 1]
        tracks.append(
            dict(code=str(run["outcome"][i]), xyz=state[:, :3].astype(float).round(5).tolist())
        )
    end = main["length"][i]
    pose = main["state"][i, : end + 1].astype(float)
    stop = main["stop"][i, :end].astype(float)
    if not np.all((stop >= 0) & (stop <= 1)):
        raise ValueError(f"Invalid stop probability in row {i}")
    return dict(
        command=prompts()[main["command"][i]],
        goal=main["goal"][i].tolist(),
        tracks=tracks,
        speed=np.linalg.norm(pose[:, 3:6], axis=1).round(4).tolist(),
        angles=np.rad2deg(pose[:, 6:9]).round(3).tolist(),
        stop=stop.round(6).tolist(),
        # The last state is the result of the final action, with no new camera query.
        rgb=_images(main["scene"][i], pose[:-1], device) if camera else [],
    )


def report(
    flight: Path,
    before: Path,
    bc: Path,
    pairs: list[int],
    out: Path,
    *,
    camera: bool = False,
    device: str = "auto",
) -> None:
    """Compare complete paired archives and embed the requested rooms in one HTML file."""
    if out.suffix.lower() != ".html" or out.resolve() in {
        p.resolve() for p in (flight, before, bc)
    }:
        raise ValueError("Choose a separate .html output file")
    runs = [_load(path) for path in (flight, before, bc)]
    n = len(runs[0]["outcome"])
    if not pairs or len(set(pairs)) != len(pairs) or min(pairs) < 0 or 2 * max(pairs) >= n:
        raise ValueError(f"Expected distinct room IDs in [0, {n // 2 - 1}]")
    scores = []
    for run in runs:
        for key in ("scene", "initial", "goal", "instruction", "command"):
            if not np.array_equal(run[key], runs[0][key]):
                raise ValueError(f"Evaluation archives disagree on {key}")
        codes = run["outcome"]
        ok = codes == "S"
        scores.append(
            dict(
                success=int(ok.sum()),
                both=int(ok.reshape(-1, 2).all(1).sum()),
                collision=int((codes == "C").sum()),
            )
        )
    rooms = []
    for pair in pairs:
        scene = runs[0]["scene"][2 * pair]
        rooms.append(
            dict(
                id=pair,
                scene=scene.tolist(),
                flights=[_episode(runs, 2 * pair + j, camera, device) for j in (0, 1)],
            )
        )
    payload = json.dumps(
        dict(hz=HZ, n=n, scores=scores, rooms=rooms), separators=(",", ":"), allow_nan=False
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML.replace("__DATA__", payload.replace("<", r"\u003c")), encoding="utf-8")


# The browser receives only numbers, validated outcome codes and fixed prompt strings.
HTML = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>Aer-JEPA · 飞行回放</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--ink:#edf5ff;--dim:#9aafc3;--line:#253747;--mint:#63efd0;--deep:#071019}
body{margin:0;background:var(--deep);color:var(--ink);
 font:14px/1.5 "Segoe UI","PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
 font-variant-numeric:tabular-nums}
main{max-width:1290px;padding:0 26px 24px;margin:auto}
header,nav,.row,.tools,.group,.brand,.tag,.status{display:flex;gap:10px;align-items:center}
header,nav,.row{justify-content:space-between}
header{min-height:80px;border-bottom:1px solid var(--line)}
.brand{font-size:21px;letter-spacing:-.5px;font-weight:700}
.brand b{font-weight:500;font-size:17px;color:#c0cede;margin-left:6px;padding-left:16px;
 border-left:1px solid #415263}
.tag,small,.foot{font-size:13px;color:var(--dim)}
.tag{letter-spacing:1.2px;font:12px ui-monospace,monospace}
.tag:before,.key:before{content:"";width:8px;height:8px;display:inline-block;border-radius:50%;
 background:var(--mint)}
nav{padding:18px 0;gap:14px;flex-wrap:wrap}
button,select{appearance:none;cursor:pointer;background:#132332;font:inherit;font-weight:600;
 color:#c1cfdf;border:1px solid #2b4050;border-radius:8px;padding:7px 14px}
button:hover,select:hover{background:#1b3346;color:white}
button:focus-visible,input:focus-visible{outline:2px solid var(--mint);outline-offset:3px}
button[aria-pressed=true]{background:#173634;border-color:var(--mint);color:var(--mint)}
#rooms{display:flex;gap:6px;flex-wrap:wrap}
#rooms button{font-family:ui-monospace,monospace;font-size:14px;min-height:36px}
#red{--door:#ff817b}#blue{--door:#75bfff}
.goal:before{content:"";display:inline-block;width:9px;height:9px;background:var(--door);
 border-radius:50%;margin-right:8px}
.goal[aria-pressed=true]{color:var(--door);background:#162634;border-color:var(--door)}
.grid{display:grid;grid-template-columns:1.1fr 1fr .98fr;gap:14px}
.card,.tools{background:#101d2a;border:1px solid var(--line);border-radius:14px;min-width:0}
.card{display:flex;flex-direction:column;padding:17px 18px;gap:14px}
h2{font-size:16px;margin:0}
#map{width:100%;display:block;min-height:0;flex:auto;background:#091520;border-radius:9px}
.keys{display:flex;justify-content:space-around;font-size:13px}
.key{white-space:nowrap}
.key:before{margin-right:7px;background:var(--c);vertical-align:1px}
#screen{width:100%;aspect-ratio:3/2;background:#071420;border-radius:9px;overflow:hidden;
 position:relative;display:grid;place-items:center}
#rgb,#alt{width:100%;height:100%;position:absolute;inset:0;image-rendering:pixelated}
#frame{position:absolute;left:8px;bottom:8px;background:#071019dc;color:white;font:12px monospace;
 border-radius:5px;padding:4px 7px}
#readout{border-top:1px solid var(--line);padding-top:13px;margin-top:auto}
#telemetry{display:grid;grid-template-columns:repeat(3,1fr);gap:13px;font-size:13px;
 color:var(--dim);margin:0 0 2px}
#telemetry b{display:block;font-size:18px;color:var(--ink);font-weight:600}
#telemetry i{font-size:12px;font-weight:400;color:var(--dim);font-style:normal;margin-left:3px}
#command{font-size:14px;color:#dfeaff;font-weight:500}
.status{font-size:12px;color:var(--mint);background:#153635;padding:2px 9px;border-radius:5px}
.S{color:var(--mint)}.F,.T{color:#ffc15c}.C{color:#ff817b}
table{width:100%;text-align:right;border-collapse:collapse}
th{text-align:right;color:var(--dim);font-size:12px;font-weight:400}
td:first-child,th:first-child{text-align:left}
td,th{padding:7px 0}
td{border-top:1px solid var(--line);font-size:14px}
#score td{font-size:13px}
td strong{font-size:16px;color:var(--mint);font-weight:600}
tr{height:37px}
#score tr{height:43px}
.rule{height:1px;background:var(--line);margin:1px 0}
.summary{margin-top:auto}
.tools{padding:14px 18px;margin-top:14px;gap:16px}
.tools button{padding:7px 10px;font-weight:600;white-space:nowrap}
#play{background:var(--mint);color:#09251f;min-width:85px;border:0;font-size:15px}
#seek{flex:1;min-width:30px;accent-color:var(--mint);cursor:pointer}
#clock{font:14px ui-monospace,monospace;white-space:nowrap}
#speed{min-width:63px}
.foot{font-size:12px;display:flex;gap:10px;flex-wrap:wrap;justify-content:space-between;
 margin:14px 0 0}
@media(min-width:1091px) and (max-height:810px){
 header{min-height:56px}nav{padding:11px 0}
 .card{padding:14px;gap:10px}#map{height:332px}
 .tools{padding:9px 14px;margin-top:11px}
 .foot{margin-top:10px}main{padding-bottom:10px}
}
@media(max-width:1090px){
 .grid{grid-template-columns:1fr 1fr}
 aside.card{display:grid;grid-column:1/-1;grid-template-columns:1fr 1fr;gap:30px}
 .summary{margin:0}.rule{display:none}
 .tools{position:sticky;bottom:6px;z-index:2}
}
@media(max-width:710px){
 main{padding:0 12px 18px}.brand b{font-size:14px;margin:0;padding-left:9px}
 header{min-height:59px}.brand{font-size:18px}.tag{display:none}
 .grid,aside.card{grid-template-columns:1fr;gap:12px}
 .card{padding:15px;gap:10px}nav{padding:12px 0}
 .tools{padding:9px;gap:8px;flex-wrap:wrap;
 box-shadow:0 0 24px #071019}
 #seek{order:-1;flex:1 0 100%;margin:6px 0}#clock{margin-left:auto;font-size:12px}
 #map{max-height:410px}#play{min-width:69px}.tools button{font-size:13px;padding:7px}
 #speed{min-width:50px}.group{gap:6px}.goal{padding:6px 10px}
}
</style>
<main>
<header>
 <div class="brand">
 <svg width="33" height="33" viewBox="0 0 36 36" stroke="#63efd0" stroke-width="2" fill="none">
 <path d="M8 8L28 28M8 28L28 8"/>
 <circle cx="8" cy="8" r="6"/><circle cx="28" cy="8" r="6"/>
 <circle cx="8" cy="28" r="6"/><circle cx="28" cy="28" r="6"/>
 <path d="M18 11L24 25L18 22L12 25Z" fill="#63efd0" stroke="#0a1824"/>
 </svg>Aer-JEPA<b>飞行回放</b>
 </div>
 <div class="tag">CRAZYFLOW &nbsp; / &nbsp; OFFLINE</div>
</header>
<nav>
 <div class="group"><small>房间</small><div id="rooms"></div></div>
 <div class="group"><small>指令目标</small>
  <button class="goal" id="red">红门</button><button class="goal" id="blue">蓝门</button>
 </div>
</nav>
<div class="grid">
 <section class="card">
  <div class="row"><h2>飞行轨迹</h2><small>俯视图 · 每格 1 m</small></div>
  <svg viewBox="0 0 420 448" id="map" role="img" aria-label="真实比例房间和三条飞行路径"></svg>
  <div class="keys" id="keys"></div>
 </section>
 <section class="card">
  <div class="row"><h2 id="view"></h2><span id="status" class="status"></span></div>
  <div id="screen">
   <img id="rgb" alt="按 JEPA 决策位姿重新渲染的前视画面">
   <svg viewBox="0 0 330 220" id="alt" role="img" aria-label="三条轨迹的高度曲线"></svg>
   <span id="frame"></span>
  </div>
  <div id="command"></div>
  <div class="row" id="readout"><small>JEPA · 机载状态</small><small id="instant"></small></div>
  <div id="telemetry"></div>
 </section>
 <aside class="card">
  <section>
   <div class="row"><h2>当前任务</h2><small>同房间 · 同初态</small></div>
   <table><thead><tr><th>模型</th><th>最终结果</th><th>时长</th><th>终点误差</th></tr></thead>
    <tbody id="tasks"></tbody></table>
  </section>
  <div class="rule"></div>
  <section class="summary">
   <div class="row"><h2>全部评测</h2><small id="size"></small></div>
   <table><thead><tr><th>模型</th><th>成功率</th><th>双门成功</th><th>碰撞</th></tr></thead>
    <tbody id="score"></tbody></table>
   <small>双门成功指同一房间的红、蓝任务均成功。碰撞按飞行次数统计。</small>
  </section>
 </aside>
</div>
<div class="tools">
 <button id="play">▶ 播放</button>
 <button id="reset" aria-label="回到起点" title="回到起点">↺</button>
 <input id="seek" type="range" min="0" value="0" step="1" aria-label="回放进度">
 <span id="clock"></span><button id="speed" aria-label="切换倍速">1×</button>
</div>
<div class="foot"><span id="note"></span>
 <span>空格播放或暂停 · ← → 逐帧 · 终点误差为三维距离</span></div>
</main>
<script>
"use strict";
const data=__DATA__;
const $=id=>document.getElementById(id);
const colors=['#63efd0','#ffbd66','#ba9bff'], names=['JEPA','原版 HT0','匹配 BC'];
const result={S:'成功',C:'碰撞',F:'错停',T:'超时'};
const sec=t=>(t/data.hz).toFixed(2)+' s';
const key=i=>`<span class="key" style="--c:${colors[i]}">${names[i]}</span>`;
const pressed=(node,on)=>node.setAttribute('aria-pressed',String(on));
let roomId=0,lane=0,episode,maxTick,tick=0,playing=false,speed=1,lastTime=0;

$('size').textContent=`${data.n/2} 间 · ${data.n} 次飞行`;
$('keys').innerHTML=names.map((_,i)=>key(i)).join('');
$('score').innerHTML=data.scores.map((s,i)=>`
 <tr><td>${key(i)}</td><td title="成功 ${s.success} / ${data.n}">
 <strong>${(100*s.success/data.n).toFixed(1)}%</strong></td>
 <td>${s.both}/${data.n/2}</td><td>${s.collision}</td></tr>`).join('');
data.rooms.forEach((r,i)=>{
 const b=document.createElement('button');
 b.textContent='#'+String(r.id).padStart(3,'0');
 b.onclick=()=>select(i,lane);
 $('rooms').append(b);
});
$('red').onclick=()=>select(roomId,0);
$('blue').onclick=()=>select(roomId,1);

function drawMap(s){
 // Forward points up, body-left at yaw zero points left. Both axes share one metre scale.
 const [front,half,,left,right,width,,redLeft]=s;
 const scale=Math.min(386/(2*half),392/(front+1));
 const X=y=>210-y*scale, Y=x=>224+scale*((front-1)/2-x);
 const leftEdge=X(half),top=Y(front),w=2*half*scale,h=(front+1)*scale;
 let svg=`<rect x="${leftEdge}" y="${top}" width="${w}" height="${h}"
   fill="#0d1e2c" stroke="#4b6172" stroke-width="2"/>`;
 for(let y=Math.ceil(-half);y<half;y++){
  svg+=`<path stroke="#1c3544" d="M${X(y)} ${top}v${h}"/>`;
 }
 for(let x=0;x<front;x++)svg+=`<path stroke="#1c3544" d="M${leftEdge} ${Y(x)}h${w}"/>`;
 [redLeft?left:right,redLeft?right:left].forEach((y,j)=>{
  const c=j?'#75bfff':'#ff817b';
  svg+=`<g fill="${c}" opacity="${j===lane?1:.65}">
   <rect x="${X(y+width/2)}" y="${top-4}" width="${width*scale}" height="8" rx="3"/>
   <text x="${X(y)}" y="${top-11}" text-anchor="middle" font-size="14">${j?'蓝门':'红门'}</text>
  </g>`;
 });
 const [gx,gy]=episode.goal;
 const goalColor=lane?'#75bfff':'#ff817b';
 svg+=`<circle cx="${X(gy)}" cy="${Y(gx)}" r="${.45*scale}" fill="${goalColor}"
  fill-opacity=".18" stroke="${goalColor}" stroke-width="2" stroke-dasharray="4 3"/>`;
 for(const start of [8,18]){
  const [x,y,a,b,z]=s.slice(start,start+5);
  if(!z)continue;
  svg+=`<rect x="${X(y+b)}" y="${Y(x+a)}" width="${2*b*scale}" height="${2*a*scale}"
    fill="#735233" stroke="#ffbe73" rx="2"/>
   <text x="${X(y)}" y="${Y(x)+4}" font-size="12" text-anchor="middle" fill="#fff1d5">
    柜 ${start===8?'A':'B'} · ${z.toFixed(2)} m</text>`;
 }
 for(const i of [2,1,0]){
  const track=episode.tracks[i];
  track.points=track.xyz.map(([x,y])=>`${X(y)},${Y(x)}`);
  svg+=`<g stroke="${colors[i]}" stroke-linejoin="round" fill="none">
   <polyline points="${track.points.join(' ')}" stroke-width="2"
    stroke-dasharray="4 4" opacity=".5"/>
   <polyline id="path${i}" stroke-width="${i?3:4}"/>
  </g><g id="tip${i}" fill="${colors[i]}" stroke="#071019" stroke-width="1.8">
   ${i?'<circle r="6"/>':'<path d="M0 -14L10 10L0 6L-10 10Z"/>'}</g>`;
 }
 $('map').innerHTML=svg;
}

function drawAltitude(ceiling){
 let svg='';
 for(let z=0;z<ceiling;z++){
  const y=192-170*z/ceiling;
  svg+=`<path d="M40 ${y}H316" stroke="#274054"/>
   <text x="8" y="${y+4}" fill="#9aafc3" font-size="12">${z} m</text>`;
 }
 for(const i of [2,1,0]){
  const pts=episode.tracks[i].xyz.map((p,t)=>`${40+276*t/maxTick},${192-170*p[2]/ceiling}`);
  svg+=`<polyline points="${pts.join(' ')}" stroke="${colors[i]}" stroke-width="2" fill="none"/>`;
 }
 $('alt').innerHTML=svg+'<path id="cursor" d="M0 12V196" stroke="white"/>';
}

function select(id,goal){
 pause();
 roomId=id; lane=goal;
 const room=data.rooms[id];
 episode=room.flights[lane];
 maxTick=Math.max(...episode.tracks.map(t=>t.xyz.length-1));
 $('seek').max=maxTick;
 [...$('rooms').children].forEach((b,i)=>pressed(b,id===i));
 pressed($('red'),!lane);pressed($('blue'),lane);
 $('command').textContent='“'+episode.command+'”';
 $('tasks').innerHTML=episode.tracks.map(({xyz,code},i)=>{
  const d=Math.hypot(...xyz.at(-1).map((v,k)=>v-episode.goal[k]));
  return `<tr><td>${key(i)}</td><td class="${code}">${result[code]}</td>
    <td>${sec(xyz.length-1)}</td><td>${d.toFixed(2)} m</td></tr>`;
 }).join('');
 const camera=episode.rgb.length>0;
 $('view').textContent=camera?'JEPA · 前视 RGB':'飞行高度对比';
 $('note').textContent=`${data.hz} Hz · 虚线为后续轨迹，圆圈为目标停靠区。`+
  (camera?'按已记录的决策位姿重渲染，结束后保留末次观测。':'姿态和停止概率来自 JEPA。');
 $('rgb').hidden=!camera;
 $('frame').hidden=!camera;
 $('alt').style.display=camera?'none':'block';
 if(!camera)drawAltitude(room.scene[2]);
 drawMap(room.scene);
 seek(0);
}

function seek(t){
 tick=Math.min(maxTick,Math.max(0,t));
 $('seek').value=tick;
 $('clock').textContent=sec(tick)+' / '+sec(maxTick);
 const end=episode.stop.length, k=Math.min(tick,end), frame=Math.min(tick,end-1);
 $('instant').textContent=sec(k);
 const [r,p,y]=episode.angles[k];
 episode.tracks.forEach(({points},i)=>{
  $('path'+i).setAttribute('points',points.slice(0,tick+1).join(' '));
  const point=points[Math.min(tick,points.length-1)];
  $('tip'+i).setAttribute('transform',`translate(${point}) rotate(${i?0:-y})`);
 });
 const code=episode.tracks[0].code;
 $('status').innerHTML=k===end
  ?`<span class="${code}">${result[code]} · ${sec(end)}</span>`:'飞行中';
 if(episode.rgb.length){
  $('rgb').src='data:image/webp;base64,'+episode.rgb[frame];
  $('frame').textContent=(k===end?'末次观测':'96 × 64')+'  /  '+sec(frame);
 }else $('cursor').setAttribute('transform',`translate(${40+276*tick/maxTick} 0)`);
 const field=(name,v,u)=>`<div>${name}<b>${v}<i>${u}</i></b></div>`;
 const prob=100*episode.stop[frame];
 $('telemetry').innerHTML=
   field('高度',episode.tracks[0].xyz[k][2].toFixed(2),'m')+
   field('速度',episode.speed[k].toFixed(2),'m/s')+
   field(k===end?'末次停止概率':'停止概率',prob.toFixed(1),'%')+
   field('横滚',r.toFixed(1),'°')+field('俯仰',p.toFixed(1),'°')+field('偏航',y.toFixed(1),'°');
 $('play').textContent=playing?'Ⅱ 暂停':tick===maxTick?'↺ 重播':'▶ 播放';
}
function pause(){
 cancelAnimationFrame(playing);
 playing=false;
 $('play').textContent=tick===maxTick?'↺ 重播':'▶ 播放';
}
function advance(now){
 const dt=1000/(speed*data.hz);
 const steps=Math.floor((now-lastTime)/dt);
 if(steps>0){seek(tick+steps);lastTime+=steps*dt}
 if(tick===maxTick)pause();
 else playing=requestAnimationFrame(advance);
}
$('play').onclick=()=>{
 if(playing){pause();return}
 if(tick===maxTick)seek(0);
 lastTime=performance.now();
 playing=requestAnimationFrame(advance);
 $('play').textContent='Ⅱ 暂停';
};
$('speed').onclick=()=>{
 speed=speed===2 ? .5 : speed*2;
 $('speed').textContent=speed+'×';
};
$('seek').oninput=e=>{pause();seek(+e.target.value)};
$('reset').onclick=()=>{pause();seek(0)};
document.addEventListener('keydown',e=>{
 if(e.key===' '){e.preventDefault();$('play').click()}
 if(['ArrowLeft','ArrowRight'].includes(e.key)){
  e.preventDefault();pause();seek(tick+(e.key==='ArrowLeft'?-1:1));
 }
});
select(0,0);
</script>
</html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("flight", "before", "bc", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--pairs", type=int, nargs="+", required=True)
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    args = parser.parse_args()
    if args.camera:
        import torch

        torch.set_num_threads(min(torch.get_num_threads(), 4))
    report(**vars(args))
