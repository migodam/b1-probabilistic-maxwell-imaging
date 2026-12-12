"""Display paired synthetic states only after the project and local seals."""
from collections import defaultdict
from html import escape
import json,csv
import numpy as np
from run import HERE,CFG,SOURCE,J,SEALS,gates


def color(v,scale):
    if scale==0.:
        g=int(round(255*np.clip(v/5.5,0.,1.)))
        return '#'+('%02x'%g)*3
    neutral=[246,248,248]
    extreme=[190,48,33] if v>=0 else [21,91,170]
    a=min(abs(v)/scale,1.)
    return '#'+''.join('%02x'%round((1-a)*u+a*w) for u,w in zip(neutral,extreme))


def draw():
    gates()
    assert json.loads((SEALS/'witness_seal.json').read_text())['complete']
    data=J/'seam_audit'
    assert json.loads((data/'fit_seal.json').read_text())['complete']
    end=json.loads(sorted(data.glob('run_*.json'))[-1].read_text())
    assert end['complete'] and end['approved_SGT']
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1370 1578" role="img" aria-labelledby="title desc">',
         '<title id="title">六件离线补偿的统一灰度切片</title>',
         '<desc id="desc">同一位置真材、封缝或去夹杂宿主、三步补偿材料，以及两种差值。补偿仅作用于细节掩膜之外。</desc>',
         '<style>text{font-family:Inter,"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif}</style>']
    def box(x,y,w,h,c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    def text(x,y,s,size=18,col='#1a354e',weight=450,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')
    def image(x,y,z,scale):
        paths=defaultdict(list)
        for (i,j),v in np.ndenumerate(z):
            paths[color(v,scale)].append(f'M{x+8*j} {y+8*i}h8v8h-8Z')
        for c,d in paths.items():
            svg.append(f'<path fill="{c}" d="{"".join(d)}" shape-rendering="crispEdges"/>')
    box(0,0,1370,1578,'#f4f8fb')
    text(42,50,'封缝或去除夹杂后，周围介质如何补偿',34,weight=700)
    text(43,91,'相同位置的 24³ 原格切面。前三列统一灰度，后两列使用不同量程。局部改动区的每个体素在整个补偿过程中固定。',19,'#47657b')
    xs=[187,419,651,906,1138]
    for j,lab in enumerate(['主态真材','缺失细节的宿主','三步补偿终态','真材减宿主','终态减宿主']):
        text(xs[j]+96,139,lab,21,weight=600,anchor='middle')
    with (HERE/'materials.csv').open() as f:
        summaries={d['material']:d for d in csv.DictReader(f)}
    rows=[]
    for i,name in enumerate(CFG['cases']):
        with np.load(SOURCE/'vault'/(name+'.npz'),allow_pickle=False) as f:
            target,base,roi=f['x_fine'],f['cf_x_fine'],f['roi_mask']
        with np.load(data/'fit'/(name+'.npz'),allow_pickle=False) as f:
            final=f['trajectory'][-1].reshape(24,24,24)
        diff,change=target-base,final-base
        assert np.array_equal(diff!=0,roi) and not np.any(change[roi])
        scores=np.array([(diff**2).sum(axis=tuple(k for k in range(3) if k!=j)) for j in range(3)])
        axis,cut=map(int,np.unravel_index(np.argmax(scores),scores.shape))
        q=summaries[name]
        ratio=int(q['bound_hits'])/int(q['variables'])
        y=160+207*i
        text(40,y+60,name,22,weight=630)
        text(40,y+96,f'{"xyz"[axis]} = {cut:02d}',18,'#49677c')
        text(40,y+132,f'触界 {100*ratio:.1f}%',17,'#49677c')
        for j,(field,scale) in enumerate(zip((target,base,final,diff,change),(0.,0.,0.,5.5,.3))):
            image(xs[j],y,np.take(field,cut,axis).T[::-1],scale)
        rows.append(dict(material=name,axis='xyz'[axis],cut=cut,roi_cells=int(roi.sum()),
                         delta_L2=float(np.linalg.norm(diff)),local_change_max=float(np.max(np.abs(change[roi]))),
                         bound_fraction=ratio))
    for j,(x,w,scale,title) in enumerate([(193,632,0.,'实对比度 χ'),(908,190,5.5,'局部替换差'),(1140,190,.3,'宿主补偿量')]):
        text(x+w/2,1435,title,18,weight=600,anchor='middle')
        for k in range(w):
            v=(2*k/(w-1)-1)*scale if scale else 5.5*k/(w-1)
            box(x+k,1451,1.1,13,color(v,scale))
        text(x,1491,'0' if not scale else f'−{scale}',17)
        if scale:
            text(x+w/2,1491,'0',17,anchor='middle')
        text(x+w,1491,f'{scale or 5.5}',17,anchor='end')
    text(42,1530,'触界比例按全部可调体素计算。每件展示真材与宿主差的平方和最大的一层，仅供封存后解释。',17,'#47657b')
    text(42,1558,'已知宿主、局部支撑和真实装配。这里展示可行补偿，不能据此推断盲成像性能或证明不可辨识。',17,'#47657b')
    svg.append('</svg>')
    (HERE/'slices.svg').write_text('\n'.join(svg)+'\n')
    with (HERE/'slices.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    draw()
