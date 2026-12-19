"""Build a small offline paired-outcome browser from the validated rollouts."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TEMPLATE = """<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>短程 VLN · 配对飞行</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#152d39;font:15px/1.6 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:32px 20px}header,footer,.legend{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
section{background:white;border:1px solid #d8e0e5;border-radius:14px;padding:20px;margin-top:16px}
h1,h2,p{margin:0}h1{font-size:28px}h2{font-size:18px}
header span,footer,p,small{color:#536977}header span{font-weight:650}
.filters{display:grid;gap:14px;grid-template-columns:1fr 1fr 140px}label{font-weight:600}
select{display:block;font:inherit;font-weight:500;color:inherit;width:100%;margin-top:6px;padding:9px;background:#f6f9fb;border:1px solid #bdcbd2;border-radius:6px}
.values{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:20px 0 10px}
.values div{padding:10px 12px;background:#f0f5f7;border-radius:8px}
strong{font-size:25px;font-weight:650;display:block} .up{color:#007568}.down{color:#b64432}
#flights{display:grid;grid-template-columns:repeat(45,minmax(0,1fr));gap:4px;min-height:140px;margin-top:14px}
.stack{display:flex;flex-direction:column;gap:3px}
.stack i{display:block;background:#d9e2e6;border-radius:2px;height:9px}
.stack .gain,.key.gain{background:#007e73}.stack .loss,.key.loss{background:#cb553b}
.stack .miss,.key.miss{background:#7c8995}.key{display:inline-block;width:11px;height:11px;background:#d9e2e6;margin:0 5px 0 10px;border-radius:2px}
.legend{font-size:13px}#detail{margin-top:8px;min-height:24px;font-size:14px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;border-bottom:1px solid #e5eaee;padding:8px}
th:first-child,td:first-child{text-align:left}th{color:#516675;font-weight:600}
tr.a{background:#e5f6f1}tr.b{background:#fff1e4}
button{color:#075a69;font:inherit;background:none;padding:0;border:0;cursor:pointer}
button:hover{text-decoration:underline}footer{padding:20px 0;font-size:13px}
@media(max-width:700px){main{padding:16px 10px}section{padding:12px}.filters{grid-template-columns:1fr}.values{grid-template-columns:1fr 1fr}#flights{gap:2px}h1{font-size:24px}strong{font-size:21px}}
</style></head>
<body><main>
<header><h1>短程 VLN · 配对飞行</h1><span>45 场景　157 任务　3 种子</span></header>
<p>同一任务和同一训练种子逐次配对。点击表格中的实验名，可更换方案 A。</p>
<section><div class="filters">
<label>方案 A<select id="a"></select></label><label>参照 B<select id="b"></select></label>
<label>训练种子<select id="seed"><option value="all">全部</option><option>0</option><option>1</option><option>2</option></select></label></div>
<p id="recipe" style="margin-top:14px"></p><div id="values" class="values"></div><p id="interval"></p></section>
<section><div class="legend"><h2>逐场景的成功变化</h2>
<div><i class="key gain"></i>新增成功<i class="key loss"></i>失去成功<i class="key"></i>都成功<i class="key miss"></i>都失败</div></div>
<div id="flights"></div><p id="detail"></p>
<small>每一列代表一个场景。每格为一对飞行，先按任务，再按种子排列。聚焦某一列可查看场景统计。</small></section>
<section><div class="legend"><h2>冻结权重复飞</h2>
<label>评测对象<select id="release"><option value="single">验证选定单模型</option><option value="ensemble">三模型集成</option></select></label></div>
<p>每格为成功数 / 碰撞数，各飞 157 次。每列只改变对应条件。区间为按场景重采样的 95% 成功率差，单位为百分点。</p>
<div class="scroll"><table><thead><tr><th>发布组合</th><th>正常</th><th>测距和里程计扰动</th><th>扰动减正常</th><th>指令错配</th><th>正常减错配</th></tr></thead><tbody id="stress"></tbody></table></div></section>
<section><h2>全部训练组</h2>
<p>按成功率排序。三个种子分别控制同一架模拟飞机，每条任务执行三次。发布集成不在此表中。</p>
<div class="scroll"><table><thead><tr><th>实验</th><th>成功</th><th>成功率</th><th>SPL</th><th>碰撞</th><th>误停</th><th>超时</th><th>可停未停</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<footer>固定高度 · 稳定前视相机 · 四向 8×8 ToF · 4 Hz 决策 · 平面导航网格碰撞
<span>基准已复用，比较具有探索性。</span></footer></main>
<script>
const data=__DATA__, el=id=>document.getElementById(id);
const number=(x,unit="")=>(x>0?"+":"")+x+unit;
const fixed=x=>Number((100*x).toFixed(2)), pct=x=>fixed(x).toFixed(2)+"%";
const names=Object.keys(data.groups);
function select(a,b){
 for(let k of ["a","b"]){
  for(let name of names) el(k).add(new Option(name,name));
  el(k).value=k==="a"?a:b;
 }
}
function render(){
 const a=el("a").value,b=el("b").value,seed=el("seed").value,all=seed==="all";
 const stats=name=>all?data.models[name]:data.runs[name][Number(seed)];
 const one=stats(a),two=stats(b),delta=one.sr-two.sr;
 const top={"refit/one":"UMT5 单步预测器再训练","refit/recursive":"UMT5 递归预测器再训练","centered":"UMT5 航点 JEPA","center-bc":"UMT5 航点监督","sig-center":"SigLIP 航点 JEPA","sig-bc":"SigLIP 航点监督","adapt/jepa":"偏移视角 JEPA","adapt/views":"偏移视角，去掉位姿一致性","adapt/bc":"偏移视角监督"};
 function recipe(label,name){let [model,ctrl,tracker]=data.groups[name];return label+"　"+top[model]+"　·　ToF "+ctrl+"　·　跟踪 "+tracker}
 el("recipe").replaceChildren(recipe("A",a),document.createElement("br"),recipe("B",b));
 const count=name=>data.outcomes.by_seed[name];
 const map=el("flights"); map.replaceChildren();
 let index=0,gain=0,loss=0;
 data.outcomes.scene_sizes.forEach((n,j)=>{
  const col=document.createElement("div"); col.className="stack"; col.tabIndex=0;
  let more=0,less=0;
  const modes=data.outcomes.target_modes.slice(index,index+n);
  const mix=[["object","物体"],["near","近点"],["doorway","门口"]].map(([k,label])=>[label,modes.filter(v=>v===k).length]).filter(it=>it[1]>0).map(it=>it.join(" ")).join("、");
  for(let t=0;t<n;t++,index++) for(let s of all?[0,1,2]:[Number(seed)]){
   let x=count(a)[s][index]==="S", y=count(b)[s][index]==="S";
   const cell=document.createElement("i"); cell.className=x?(y?"ok":"gain"):(y?"loss":"miss");
   if(x&&!y)more++; if(y&&!x)less++; col.append(cell);
  }
  gain+=more; loss+=less;
  const line="场景 "+data.outcomes.scene_ids[j]+"　"+n+" 个任务（"+mix+"）　新增成功 "+more+" 次　失去成功 "+less+" 次";
  col.onmouseenter=col.onfocus=()=>el("detail").textContent=line;
  col.setAttribute("aria-label",line);map.append(col);
 });
 el("detail").textContent="共 "+one.episodes+" 对飞行，新增成功 "+gain+" 次，失去成功 "+loss+" 次。";
 const tiles=[["A 成功率",pct(one.sr)],["B 成功率",pct(two.sr)],["成功率变化",number(fixed(delta)," 个百分点"),delta],["碰撞次数变化",number(one.collisions-two.collisions),two.collisions-one.collisions]];
 el("values").replaceChildren();
 for(let [label,value,d] of tiles){let box=document.createElement("div"),v=document.createElement("strong");box.textContent=label;v.textContent=value;v.className=d>0?"up":d<0?"down":"";box.append(v);el("values").append(box)}
 const direct=data.pairs[a+" minus "+b], rev=data.pairs[b+" minus "+a];
 const joint=data.joint[a+" minus "+b], reverseJoint=data.joint[b+" minus "+a];
 let interval=direct||rev;
 el("interval").textContent="区间仅在已审计的全种子配对中显示。";
 if(all&&interval){
  let [lo,hi]=interval;
  if(!direct)[lo,hi]=[-hi,-lo];
  el("interval").textContent="按场景重采样 10,000 次，成功率变化的 95% 区间为 ["+fixed(lo)+", "+fixed(hi)+"] 个百分点。";
 }
 if(all&&(joint||reverseJoint)){
  let [lo,hi]=joint||reverseJoint;
  if(!joint)[lo,hi]=[-hi,-lo];
  const family=[a,b].includes("recovery")?"相对上一轮的全部比较":"九项上层对照";
  if(!interval)el("interval").textContent="";
  el("interval").textContent+=" 在"+family+"中，95% 同时区间为 ["+fixed(lo)+", "+fixed(hi)+"] 个百分点。";
 }
 el("rows").replaceChildren();
 for(let k of [...names].sort((x,y)=>stats(y).sr-stats(x).sr)){
  const v=stats(k),r=document.createElement("tr"),l=document.createElement("button");
  l.textContent=k;l.onclick=()=>{el("a").value=k;render();window.scrollTo(0,0)};
  r.className=k===a?"a":k===b?"b":"";r.insertCell().append(l);
  for(let val of [v.successes,pct(v.sr),v.spl.toFixed(4),v.collisions,v.false_stops,v.timeout,v.missed_stops])r.insertCell().textContent=val;
  el("rows").append(r);
 }
}
function stress(){
 const who=el("release").value,rows=data.release[who];
 el("stress").replaceChildren();
 for(const p of rows){
  let row=document.createElement("tr");row.insertCell().textContent=p[0];
  for(let item of p.slice(1)){
   const cell=row.insertCell();
   if(item.length===2){cell.textContent=item.join(" / ");continue}
   const [mid,lo,hi]=item.map(fixed);
   cell.textContent=number(mid)+" ["+lo+", "+hi+"]";
   cell.className=lo>0?"up":hi<0?"down":"";
  }
  el("stress").append(row);
 }
}
el("release").onchange=stress;
stress();
select("copy-static-sig","recovery");
for(let k of ["a","b","seed"]) el(k).onchange=render;
render();
</script></body></html>
"""


def build(report):
    fields = (
        "episodes",
        "successes",
        "sr",
        "spl",
        "collisions",
        "false_stops",
        "timeout",
        "missed_stops",
    )

    def pick(row):
        return {key: row[key] for key in fields}

    def stress_rows(role):
        result = []
        pairs = report["deployment"]["pairs"]

        def flights(name):
            row = report["deployment"]["rows"][name][role]
            return [row["successes"], row["collisions"]]

        def interval(name):
            pair = pairs[name]["sr"]
            return [pair["delta"], *pair["ci95"]]

        for name in ("copy", "copy-static", "copy-static-sig", "sig-static", "progress"):
            normal = "deploy-progress" if name == "progress" else name + "-export"
            result.append(
                [
                    normal,
                    flights(normal),
                    flights("noise-" + name),
                    interval(f"{name} {role} noise minus clean"),
                    flights(name + "-shuffle"),
                    interval(f"{name} {role} vs shuffled"),
                ]
            )
        return result

    result = {
        "release": {key: stress_rows(key) for key in ("single", "ensemble")},
        "joint": {
            key: bounds
            for family in report["simultaneous_sr"].values()
            for key, bounds in family["pairs"].items()
        },
        "groups": report["groups"],
        "models": {n: pick(r) for n, r in report["models"].items()},
        "runs": {n: [pick(r) for r in report["runs"] if r["name"] == n] for n in report["models"]},
        "outcomes": report["outcomes"],
        "pairs": {key: pair["sr"]["ci95"] for key, pair in report["pairs"].items()},
    }
    raw = json.dumps(result, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.replace("__DATA__", raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=ROOT / "reports/updates.json")
    p.add_argument("--output", type=Path, default=ROOT / "reports/updates.html")
    args = p.parse_args()
    args.output.write_text(build(json.loads(args.report.read_text())))
