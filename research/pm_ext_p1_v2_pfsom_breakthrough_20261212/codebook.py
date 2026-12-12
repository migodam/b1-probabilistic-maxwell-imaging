"""Publish the finite two-point experiment and switch sensitivities without test labels."""
import csv,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
W=D.parents[1]/'.artifacts'/D.name/'cavity'/'witness'
def evidence(geometry):
    with np.load(W/(geometry+'_all_codes.npz')) as data:
        gap=data['delta_norms_sigma']
        ids=data['level_ids']
        old=np.linalg.norm(data['original_norms_sigma'])
        code=ids[gap.argmax()]
        assert np.array_equal((ids-1)@(3**np.arange(7,-1,-1)),np.arange(6561))
    with np.load(W/(geometry+'_all_tangents.npz')) as arr:
        assert np.array_equal(ids,arr['level_ids'])
        gain=arr['single_gain']
    with open(D/'cavity/evidence/optimal_code.csv') as f:
        row=next(r for r in csv.DictReader(f) if r['geometry']==geometry)
    assert ''.join(map(str,code))==row['max_code']
    ports=np.load(D.parents[1]/'.artifacts/port_maxwell_highq_parasitic_20261209'/geometry/'legal.npz')['p4_active']
    return dict(gap=gap.tolist(),gain=gain.tolist(),old=old,distance=float(row['material_gap']),
                best=int(gap.argmax()),ports=(np.setdiff1d(np.arange(12),ports)+1).tolist())
data=json.dumps([evidence(g) for g in ['near','closed_modal']],ensure_ascii=False,separators=(',',':'))
page=r"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>6,561 种加载的分辨极限 · P1-v2</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f0f4f6;font:16px/1.7 system-ui,"PingFang SC",sans-serif;color:#142f45;font-variant-numeric:tabular-nums}
main,nav,footer{width:min(1100px,96%);margin:auto}nav,footer{display:flex;gap:22px;flex-wrap:wrap;padding:17px 0;font-size:14px;align-items:center}
nav strong{margin-right:auto;letter-spacing:.11em}a{color:#03756c;text-underline-offset:4px}
article{padding:clamp(16px,3.6vw,40px);background:white;border-top:4px solid #03786e}
h1{font-size:clamp(1.7rem,4.7vw,2.4rem);line-height:1.3;margin:0 0 12px}h2{font-size:18px;margin:.2em 0}
p{margin:.6em 0}small,.note{color:#496377;font-size:14px}button,input,select{font:inherit;cursor:pointer;color:inherit}button,select{background:white;border:1px solid #b3c7cf;border-radius:5px;padding:6px 14px;font-size:15px}button:hover{background:#e2f6f2}
:focus-visible{outline:3px solid #d46d34;outline-offset:2px}
.row{display:flex;flex-wrap:wrap;gap:9px;align-items:center;justify-content:space-between}.controls{padding:18px 0 8px}
#states{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:clamp(3px,1vw,10px);margin:12px 0}
#states div{display:flex;flex-direction:column;text-align:center;gap:4px;color:#4d6574}#states button{padding:5px 0;font-weight:580}
#states [aria-pressed=true],button.active{color:white;background:#006e66;border-color:#006e66}
#states [data-v="2"][aria-pressed=true]{background:#173952;border-color:#173952}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);margin:20px 0;gap:1px;background:#395a6b}
.tiles>div{background:#16364e;color:white;padding:16px 22px}
.tiles b{display:block;color:#93e1cf;font-size:clamp(1.22rem,3vw,1.95rem);line-height:1.6}
.detail{display:grid;grid-template-columns:1.05fr 1fr;gap:4%;align-items:start;border-top:1px solid #cee0e7;padding:18px 0}
#distribution{display:block;width:100%;cursor:crosshair;height:auto}
#n{width:100%;accent-color:#00796d}#exact{width:120px;border:1px solid #b3c7cf;background:white;padding:5px;border-radius:4px}
#code{letter-spacing:.15em;color:#006e66;font:600 18px ui-monospace,monospace}
.cond{border-left:3px solid #07867a;padding:6px 12px;background:#edf7f6}
@media(max-width:700px){.detail{grid-template-columns:100%;gap:12px}.tiles{grid-template-columns:1fr}.tiles>div{padding:10px 14px}.tiles b{display:inline-block;float:right;line-height:1.35}
#states div{font-size:11px}nav{gap:12px}nav strong{width:100%}.tiles{font-size:14px}article{padding:14px}}
</style></head><body>
<nav><strong>PORT–MAXWELL　/　P1 · v2</strong><a href="./">报告</a><a href="theory.html">证明与条件</a><a href="explore.html">反演切片</a></nav>
<main><article><h1>知道两件候选，选哪种开关还能分辨？</h1>
<p>给每个寄生口选一档负载。程序会查出该码在 3 GHz 上的全波差异，并算出两种材料等可能时，重复读出的最佳判别正确率。</p>
<div class="row controls"><select aria-label="夹具" id="geo"><option value="0">开腔</option><option value="1">闭腔</option></select>
<output id="code"></output><div><button id="binary">仅第一、三档</button> <button id="top" class="active">最佳单码</button></div></div>
<div id="states" aria-label="八个开关"></div>
<small>反射系数　1 号 −0.664−0.317i　　2 号 −0.189+0.732i　　3 号 0.760+0.227i</small>
<div class="tiles" aria-live="polite"><div>单次差波 / σ <b id="single"></b></div><div>重复读出正确率 <b id="rate"></b></div><div>任意选码上限 <b id="bound"></b></div></div>
<div class="detail"><div><h2>6,561 码中的位置</h2><small id="rank"></small>
<svg id="distribution" viewBox="0 0 452 202" role="img" aria-label="从最弱至最强排列的全部码字差波，橙点为所选码"></svg>
<div class="note">横轴按差波从小到大排序，纵轴为最佳单码的百分比。点选曲线可以换码。</div></div>
<div><div class="row"><label for="exact"><b>相同驻留的读出次数</b></label><input id="exact" type="number" value="20" min="1" max="1000000"></div>
<input type="range" id="n" min="0" max="6" step=".001" aria-label="对数读出次数">
<div class="row note"><span>1</span><span>100</span><span>1 万</span><span>100 万</span></div>
<p class="row"><button id="reset">回到 20 次</button><button id="n95">最佳码达到 95%</button></p>
<div id="story" class="cond"></div><p class="note" id="warning"></p></div></div>
<h2>与实际反演的区别</h2>
<p>这里的两件材料由同一个均匀锚生成，在第 1、3 档任意组合下近乎等波。开腔与闭腔各有一对，未使用测试标签。差波按四个主动口上三角的十个复数合并，σ 是每个实分量的热噪声标准差。每次读出包含 4 个主动激励，每个激励驻留 0.1341 秒，噪声独立同分布。超过 20 次为预算外推，另需切换和校准开销。</p>
<p>若单码差波范数除以 σ 为 d，重复 N 次的正确率为 Φ(√N d/2)。Φ 为标准正态分布函数。最佳单码的重复实验可以模拟任意按过去数据选码的策略，因而右侧数值也是自适应策略的上限。不同频率、负载或噪声模型需要重新计算。</p>
</article></main><footer><a href="cavity/evidence/optimal_code.csv">有限材料对</a><a href="cavity/evidence/peak_ternary.csv">局部增益</a><a href="handoff.html">公式和数据复算</a></footer>
<script>
const all=@@DATA@@;
const el=id=>document.getElementById(id);
let d,order,sel,N=20;
function phi(x){
 if(x>=8.4)return 1;
 let term=x,sum=x;
 for(let j=3;j<=301;j+=2){term*=x*x/j;sum+=term;if(term<1e-17*sum)break}
 return Math.min(1,.5+Math.exp(-x*x/2)*sum/Math.sqrt(2*Math.PI));
}
const rate=x=>(phi(x/2)*100).toFixed(5)+'%';
const fmt=x=>x<.0001?x.toExponential(3):x.toPrecision(4);
const count=x=>x>1e10?x.toExponential(3):x.toLocaleString('zh');
const digits=x=>x.toString(3).padStart(8,'0').split('').map(n=>+n+1);
function choose(x){
 sel=x;
 const v=digits(sel);
 el('code').textContent=v.join('');
 el('states').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.v===v[+b.dataset.i]?'true':'false'));
 const peak=d.gap[d.best];
 const pos=order.indexOf(sel);
 el('rank').textContent='从大到小第 '+(order.length-pos).toLocaleString('zh')+' 名 · 单次分离度为最佳的 '+(100*d.gap[sel]/peak).toFixed(2)+'%';
 const X=i=>40+400*i/(order.length-1),Y=i=>165-148*d.gap[order[i]]/peak;
 let svg='',p='';
 for(const u of [0,.25,.5,.75,1]){
  let y=165-148*u;svg+='<path d="M40 '+y+' H440" stroke="#cfdee5"/><text x="32" y="'+(y+4)+'" fill="#425e75" text-anchor="end" font-size="11">'+100*u+'%</text>';
 }
 for(let i=0;i<order.length;i+=4)p+='L'+X(i).toFixed(2)+' '+Y(i).toFixed(2)+' ';
 svg+='<path d="M40 165 '+p+'L440 17" fill="none" stroke="#147f73" stroke-width="2.2"/>';
 svg+='<line x1="'+X(pos)+'" x2="'+X(pos)+'" y1="'+Y(pos)+'" y2="165" stroke="#b44929"/><circle cx="'+X(pos)+'" cy="'+Y(pos)+'" r="5.4" fill="#be4f2a" stroke="white" stroke-width="1.5"/>';
 svg+='<g fill="#425e75" font-size="12"><text x="40" y="188">最小</text><text x="240" y="188" text-anchor="middle">中位</text><text x="440" y="188" text-anchor="end">最大</text></g>';
 el('distribution').innerHTML=svg;
 el('single').textContent=fmt(d.gap[sel]);
 el('warning').textContent=(!v.includes(2)?'当前只用二态，极小差异包含数值校正残差，不应解释为可测信号。':'')+(d===all[1]?'闭腔反例仅有很小的材料差，用于检验局部现象。':'');
 update();
}
function update(){
 const best=d.gap[d.best],req=Math.ceil((3.2897072539029444/best)**2);
 el('rate').textContent=rate(Math.sqrt(N)*d.gap[sel]);
 el('bound').textContent=rate(Math.sqrt(N)*best);
 el('exact').value=N;el('n').value=Math.log10(N);
 el('n95').disabled=req>1e6;
 el('n95').title=req>1e6?'超过图示上限 100 万次':'';
 el('story').textContent='两件材料的欧氏距离为 '+fmt(d.distance)+'。原 20 码正确率为 '+rate(d.old)+'。允许重复最佳码，达到 95% 至少需要 '+count(req)+' 次。这个码另用于局部灵敏度检验，重复 '+count(N)+' 次时，新增 16 维能达到的最大线性信号为 '+fmt(d.gain[sel]*Math.sqrt(N))+'σ（每格 RMS 0.10）。';
}
function init(){
 d=all[+el('geo').value];order=Array.from(d.gap.keys()).sort((i,j)=>d.gap[i]-d.gap[j]);
 const h=el('states'); h.replaceChildren();
 d.ports.forEach((port,i)=>{
  const box=document.createElement('div'); box.textContent='口 '+port;
  for(let v=1;v<=3;v++){
   const b=document.createElement('button');b.dataset.i=i;b.dataset.v=v;b.textContent=v;
   b.setAttribute('aria-label','端口 '+port+' 第 '+v+' 档');
   b.onclick=()=>choose(sel+(v-digits(sel)[i])*3**(7-i));
   box.appendChild(b);
  } h.appendChild(box);
 });
 N=20;choose(d.best);
}
el('distribution').onclick=e=>{let b=el('distribution').getBoundingClientRect();let t=((e.clientX-b.left)*452/b.width-40)/400;choose(order[Math.round(Math.max(0,Math.min(1,t))*(order.length-1))])};
el('geo').onchange=init;el('n').oninput=e=>{N=Math.round(10**(+e.target.value));update()};
el('exact').onchange=e=>{N=Math.max(1,Math.min(1e6,Math.round(+e.target.value||20)));update()};
el('reset').onclick=()=>{N=20;update()};
el('n95').onclick=()=>{N=Math.ceil((3.2897072539029444/d.gap[d.best])**2);choose(d.best)};
el('top').onclick=()=>choose(d.best);
el('binary').onclick=()=>choose(parseInt('02020202',3));init();
</script></body></html>"""
(D/'codebook.html').write_text(page.replace('@@DATA@@',data),encoding='utf-8')
