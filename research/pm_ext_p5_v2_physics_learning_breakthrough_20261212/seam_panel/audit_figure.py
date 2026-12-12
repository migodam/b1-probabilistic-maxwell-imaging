"""Draw only solver-residual and elapsed-time receipts, without opening measurements."""
import csv, json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def draw():
    q = json.loads((HERE/'summary.json').read_text())
    with (HERE/'states.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert q['rhs']==1080 and len(rows)==60
    names = sorted({r['material'] for r in rows})
    freqs = sorted({float(r['frequency_ghz']) for r in rows})
    ink,dim = '#17324b','#51697d'
    paper,white = '#f4f8fa','#ffffff'
    colors = ['#00796f','#4564ad']
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 708" role="img" aria-labelledby="title desc">',
           '<title id="title">两态 24³ 原场方程的逐右端验收</title>',
           '<desc id="desc">六件独立宿主各有两个局部状态，五频共一千零八十个右端，图中每格为十八个右端的最大相对残差。</desc>',
           '<style>text{font-family:Inter,"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif}</style>']
    def box(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')
    def txt(x,y,s,size=17,color=ink,weight=400,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>')
    box(0,0,1280,708,paper)
    txt(45,55,'六件材料，两种局部状态，共 1,080 个开路右端',32,ink,700)
    txt(46,91,'每个单元格给出 18 个右端中最大的全域原方程相对残差，单位为 10⁻⁷。两态使用同一装配及网格。',19,dim)
    for col,role in enumerate(('main','cf')):
        left = 42+col*606
        box(left,122,586,400,white,18)
        txt(left+24,165,['主态    含气缝或高介电夹杂','反事实    局部恢复为宿主'][col],22,colors[col],650)
        txt(left+26,204,'GHz',16,dim)
        for j,freq in enumerate(freqs):
            txt(left+154+j*93,204,f'{freq:.2f}',17,dim,550,'middle')
        for i,name in enumerate(names):
            y=221+47*i
            txt(left+24,y+26,name,16,ink,550)
            for j,freq in enumerate(freqs):
                a = [float(r['max_original_residual']) for r in rows if r['role']==role and
                     float(r['frequency_ghz'])==freq and r['material']==name]
                assert len(a)==1
                val=a[0]*1.e7
                x=left+154+j*93
                base=colors[col]
                rgb=[int(base[k:k+2],16) for k in (1,3,5)]
                alpha=min(val/6.0,1.)
                fill='#'+''.join(f'{round(255+(v-255)*alpha):02x}' for v in rgb)
                box(x-44,y,88,42,fill,6)
                txt(x,y+27,f'{val:.2f}',18,white if alpha>.64 else ink,550,'middle')
    box(42,540,1192,111,white,17)
    columns=[(71,'原方程门槛','1.00 × 10⁻⁵'),(306,'最大相对残差',f"{q['max_original_residual']*1.e7:.3f} × 10⁻⁷"),
             (570,'采集墙钟',f"{q['worker_wall_s']:.2f} s"),(793,'进程 CPU',f"{q['worker_cpu_s']:.2f} s"),
             (1009,'平均 CPU 核数',f"{q['average_cpu_cores']:.4f}")]
    for x,lab,val in columns:
        txt(x,579,lab,17,dim)
        txt(x,621,val,26,ink,650)
    txt(46,686,'数值审核只检验离散方程的求解精度，不能据此判定复波可辨性或细节恢复。',17,dim)
    svg.append('</svg>')
    (HERE/'field_audit.svg').write_text('\n'.join(svg)+'\n')


if __name__=='__main__':
    draw()
