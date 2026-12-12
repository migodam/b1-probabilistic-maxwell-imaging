"""Interactive, self-contained view of the already sealed B predictions and scalars."""
from pathlib import Path
import csv,json,numpy as np
D=Path(__file__).resolve().parent
A=D.parents[1]/'.artifacts'/D.name/'cavity'
columns=['error_weak_over_truth','h1_clean_norm','h2_clean_norm','rel_l2','inside_rel_l2','bg_rms','iou','wall_s','nfev','error_weak_energy','error_weak_pct_total']
data={}
for loop in range(1,6):
    folder='L'+str(loop)
    with (D/'cavity/evidence'/folder/'by_object.csv').open() as f:
        for r in csv.DictReader(f):
            g=r['geometry'];i=int(r['object'][-2:])-1;m=r['method']
            rec=data.setdefault(folder,{}).setdefault(g,{}).setdefault(m,[None]*6)
            assert rec[i] is None
            with np.load(A/folder/'fits'/r['source'].split('/')[-1],allow_pickle=False) as z:
                rec[i]=[[float(r[k]) for k in columns],np.round(z['x'].ravel(),4).tolist()]
assert all(all(y is not None and len(y[1])==216 for y in t) for l in data.values() for g in l.values() for t in g.values())
html="""<!doctype html>
<html lang="zh-Hans"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>把六件材料逐件对齐 · Port–Maxwell P1-v2</title>
<style>
*{box-sizing:border-box}body{margin:0;font:16px/1.65 -apple-system,"PingFang SC","Noto Sans SC",sans-serif;color:#15364e;background:#f1f5f7;font-variant-numeric:tabular-nums}
main,header{max-width:1130px;margin:auto;padding:22px clamp(12px,3vw,44px)}
main{background:white;border-top:3px solid #04756a}header{display:flex;gap:20px;font-size:.92rem;flex-wrap:wrap}header b{margin-right:auto}
h1{font-size:clamp(1.65rem,3vw,2.36rem);letter-spacing:-.035em;line-height:1.25;margin:14px 0}a,.good{color:#007466}.bad{color:#bf462a}
p,small{color:#576e7c}h2{font-size:1.2rem;margin:1.5em 0 .4em}
select,button{font:inherit;color:inherit;padding:6px 9px;border:1px solid #bdcfd7;border-radius:4px;background:white;max-width:100%}
label{display:flex;flex-direction:column;gap:6px;color:#476477;font-size:.9rem}
.controls{display:grid;grid-template-columns:1.7fr 1fr 1.35fr 1.35fr;gap:15px;padding:12px 0}
.stats{background:#12354c;color:white;padding:17px 22px;margin:14px 0;display:flex;justify-content:space-between;gap:10px}.stats span{color:#accfd5;font-size:.85rem}.stats b{display:block;font-size:1.4rem}
.ow{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.92rem;white-space:nowrap;text-align:right}td,th{padding:9px;border-bottom:1px solid #e2eaef}th{font-weight:500;background:#eff5f6}td:first-child,th:first-child{text-align:left}td small{display:block;font-size:.76rem}
tbody tr{cursor:pointer}tbody tr:hover,tr.sel{background:#e6f4f1}td button{padding:3px 5px;border:0;background:none;cursor:pointer}tr.sel td:first-child{border-left:3px solid #007466}
.slice{display:flex;align-items:center;flex-flow:row wrap;gap:15px;font-size:.9rem}input{accent-color:#007466}
.views{display:grid;grid-template-columns:1fr 1fr;gap:3%;margin:18px 0 10px}
.planes{display:grid;grid-template-columns:repeat(3,1fr);gap:7px}svg{width:100%;height:auto;display:block}
.scale{display:inline-block;width:145px;height:.8em;background:linear-gradient(90deg,#f1f6f4,#a3d6c9,#369a9c,#1d577b,#112644);margin:0 8px}
@media(max-width:680px){.controls,.stats{display:grid;grid-template-columns:1fr 1fr}.views{grid-template-columns:1fr}.stats b{font-size:1.18rem}header{gap:9px}table{font-size:.86rem}td{padding:6px}}
</style></head>
<body><header><b>PORT–MAXWELL　/　P1-v2</b><a href="index.html">研究结果</a><a href="theory.html">证明</a><a href="cavity/index.html">单频详表</a></header>
<main><h1>哪几件材料真正改善？</h1>
<p>在左、右两种方法间逐件核对。大字为右侧结果，下面的小字是右减左。绿字表示改善，橙字表示恶化。点击样本查看两种材料估计。</p>
<div class="controls">
<label>实验轮次<select id="loop"><option value="L1">1　回拉与极化</option><option value="L2">2　全场谱分块</option><option value="L3" selected>3　材料跃变</option><option value="L4">4　机制反证</option><option value="L5">5　放宽次数</option></select></label>
<label>夹具<select id="geo"><option value="closed_modal">闭腔</option><option value="near">开腔</option></select></label>
<label>左侧参照<select id="base"></select></label><label>右侧方法<select id="arm"></select></label></div>
<div class="stats" id="stats" aria-live="polite"></div>
<div class="ow"><table><thead><tr><th>材料</th><th>弱量 W</th><th>H1</th><th>H2</th><th>全图</th><th>内部</th><th>背景</th><th>IoU</th><th>返回秒数</th></tr></thead><tbody id="panel"></tbody></table></div>
<p><small>H1、H2 为隐藏接收与新频率的清洁复波误差，差值单位为百分点。胜负用未舍入数计算。中位数之差与六项配对差的中位数可能不同。</small></p>
<h2 id="name"></h2><div class="slice">三个轴均取第 <b id="level">3</b> 层 <input type="range" min="1" max="6" step="1" value="3" aria-label="切面序号" id="z"> <span>χ　0<span class="scale"></span>4</span></div>
<div class="views" id="views"></div><div class="ow"><table id="notes"></table></div>
<p><small>每行三图依次为固定 x、y、z 的 6 × 6 切面，颜色表示估计对比度。把光标移至方格可见数值。弱平方为未归一值，份额分母为相应材料总平方误差。可在<a id="source">原始评分表</a>中查阅更多指标。</small></p>
<p><a href="cavity/figures/L3/material_atlas.pdf">打开第三轮同色标参考与体积图册</a>　·　<a href="cavity/figures/L3/phase_atlas.pdf">查看迭代路径</a></p></main>
<script>
const rows=DATA_BLOCK, $=s=>document.getElementById(s), names=['01 斜椭球','02 偏置双球','03 偏心壳','04 交叉杆','05 渐变胶囊','06 三叶体'];
let selected=2;
const cohort=()=>rows[$('loop').value][$('geo').value],choice=key=>cohort()[$(key).value];
function options(){for(const k of ['base','arm']){$(k).innerHTML=Object.keys(cohort()).map(t=>'<option>'+t+'</option>').join('')}
$('base').value='dbim';$('arm').value=({L1:'exact',L2:'split'})[$('loop').value]||'root';draw()}
function pick(i){selected=i;draw()}
function med(a){let t=a.slice().sort((a,b)=>a-b);return (t[2]+t[3])/2}
function fmt(x,j){return (j==1||j==2)?(100*x).toFixed(2)+'%':x.toFixed(j==0?4:3)}
function draw(){
const a=choice('base'),b=choice('arm');
let counts=[0,0,0,0];$('panel').innerHTML=b.map((e,i)=>{
let good=e[0].slice(0,3).map((v,j)=>v<a[i][0][j]);if(good.every(Boolean))counts[3]++;good.forEach((t,j)=>{if(t)counts[j]++});
return '<tr class="'+(selected===i?'sel':'')+'" onclick="pick('+i+')"><td><button>'+names[i]+'</button></td>'+e[0].slice(0,8).map((x,j)=>{
const d=x-a[i][0][j],diff=(d>0?'+':'')+fmt(d,j).replace('%','');return '<td>'+fmt(x,j)+'<small class="'+(d==0?'':(j==6?d>0:d<0)?'good':'bad')+'">'+diff+'</small></td>'}).join('')+'</tr>'}).join('');
$('stats').innerHTML=['弱量中位数','H1 中位数','H2 中位数','同件三项都改善'].map((t,j)=>'<div><span>'+t+'</span><b>'+(j==3?counts[3]+' / 6':[a,b].map(q=>fmt(med(q.map(x=>x[0][j])),j)).join(' → '))+'</b></div>').join('');
$('source').href='cavity/evidence/'+$('loop').value+'/by_object.csv';slices()}
function rgb(x){
const stops=[[241,246,244],[163,214,201],[54,154,156],[29,87,123],[17,38,68]],i=Math.min(3,Math.floor(x));return 'rgb('+stops[i].map((v,k)=>Math.round(v+(x-i)*(stops[i+1][k]-v))).join(',')+')'}
function slices(){
let n=+$('z').value-1;$('level').textContent=n+1;$('name').textContent=names[selected]+'　/　材料估计';
$('views').innerHTML=['base','arm'].map(k=>{
const [r,x]=choice(k)[selected];
return '<div><b>'+$ (k).value+'</b><div class="planes">'+[0,1,2].map(ax=>{
let s='<svg viewBox="0 0 60 60" role="img" aria-label="估计切面">';for(let u=0;u<6;u++)for(let v=0;v<6;v++){const idx=[u,v];idx.splice(ax,0,n);let w=x[idx[0]*36+idx[1]*6+idx[2]];s+='<rect x="'+u*10+'" y="'+(5-v)*10+'" width="9.84" height="9.84" fill="'+rgb(w)+'"><title>χ = '+w.toFixed(4)+'</title></rect>'}return s+'</svg>'}).join('')+'</div></div>'}).join('');
$('notes').innerHTML='<tr><th>方法</th><th>弱平方</th><th>弱误差份额</th><th>原式评估次数</th></tr>'+['base','arm'].map(k=>{let r=choice(k)[selected][0];return '<tr><td>'+$(k).value+'</td><td>'+r[9].toFixed(4)+'</td><td>'+r[10].toFixed(2)+'%</td><td>'+r[8]+'</td></tr>'}).join('')}
$('loop').onchange=options;for(const x of ['geo','arm','base'])$(x).onchange=draw;
$('z').oninput=slices;options();
</script></body></html>"""
(D/'explore.html').write_text(html.replace('DATA_BLOCK',json.dumps(data,separators=(',',':'),allow_nan=False)))

