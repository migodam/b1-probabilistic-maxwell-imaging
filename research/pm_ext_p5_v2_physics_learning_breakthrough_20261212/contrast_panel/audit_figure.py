"""SVG of field-equation receipts, no material, prediction or measurement payload."""
from pathlib import Path
import json,csv
from html import escape

HERE=Path(__file__).resolve().parent


def draw():
    q=json.loads((HERE/'summary.json').read_text())
    with (HERE/'states.csv').open() as f:
        rows=list(csv.DictReader(f))
    with (HERE/'materials.csv').open() as f:
        materials=list(csv.DictReader(f))
    assert len(rows)==30 and len(materials)==6 and q['rhs']==540
    colors=['#006f70','#4f61a4']
    ink,dim='#142f4d','#466580'
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 715" role="img" aria-labelledby="title desc">',
         '<title id="title">厚壁大空腔与高介电夹杂的原方程复核</title>',
         '<desc id="desc">每件五个频率，每频十八个开路右端，三十个状态的最大相对残差和六件的采集时间。</desc>',
         '<style>text{font-family:Inter,"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif}</style>']
    def box(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')
    def txt(x,y,t,size=17,color=ink,w=450,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{color}" text-anchor="{anchor}">{escape(t)}</text>')
    box(0,0,1320,715,'#f4f8fa')
    txt(43,55,'六件独立材料，共 540 个开路右端通过原方程审核',32,ink,680)
    txt(44,95,'每格为同一件、同一频率下 18 个右端的最大相对残差，单位为 10⁻⁷。条形表示含装置建立和写库的活动时间。',19,dim)
    box(37,126,1246,389,'#ffffff',16)
    txt(57,170,'材料',18,dim,600)
    txt(194,170,'内部结构',18,dim,600)
    txt(933,170,'活动时间 / 秒',18,dim,600)
    freqs=sorted({float(r['frequency_ghz']) for r in rows})
    for j,f in enumerate(freqs):
        txt(410+107*j,170,f'{f:.2f} GHz',17,dim,550,'middle')
    kinds=['长空腔','封闭环管','斜面空腔','三段阶跃核','双螺旋叶片','斜切夹层']
    largest=max(float(m['active_s']) for m in materials)
    for i,m in enumerate(materials):
        name=m['material']
        y=193+51*i
        color=colors[int(i>=3)]
        txt(57,y+28,name,18,ink,600)
        txt(194,y+28,kinds[i],18,color,600)
        for j,f in enumerate(freqs):
            z=[float(r['max_original_residual']) for r in rows if r['material']==name and float(r['frequency_ghz'])==f]
            assert len(z)==1
            a=z[0]/q['max_original_residual']
            fill='#'+''.join(f'{round(255+(int(color[k:k+2],16)-255)*a):02x}' for k in (1,3,5))
            x=410+107*j
            box(x-51,y,102,45,fill,5)
            txt(x,y+29,f'{z[0]*1.e7:.2f}',18,'white' if a>.63 else ink,570,'middle')
        t=float(m['active_s'])
        box(934,y+13,236,18,'#e8eff3',6)
        box(934,y+13,236*t/largest,18,color,6)
        txt(1242,y+28,f'{t:.2f}',18,color,550,'end')
    box(37,533,1246,107,'#ffffff',16)
    for x,key,value in [(63,'验收上限','1.00 × 10⁻⁵'),(281,'最大相对残差',f"{q['max_original_residual']*1.e7:.3f} × 10⁻⁷"),
                        (558,'进程墙钟',f"{q['worker_wall_s']:.2f} s"),(798,'CPU 时间',f"{q['worker_cpu_s']:.2f} s"),
                        (1030,'平均 CPU 核数',f"{q['average_cpu_cores']:.4f}")]:
        txt(x,573,key,17,dim)
        txt(x,614,value,26,ink,670)
    txt(45,685,'计时为实际生成进程。首件含五个装置的冷启动。场方程残差不代表留出复波误差、材料误差或局部结构恢复率。',17,dim)
    svg.append('</svg>')
    (HERE/'field_audit.svg').write_text('\n'.join(svg)+'\n')


if __name__=='__main__':
    draw()
