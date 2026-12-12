"""Render paired changes directly from the material-level CSV files."""
import csv
from pathlib import Path
Z=Path(__file__).resolve().parent
def read(key):
    with (Z/'evidence'/(key+'.csv')).open() as f:
        return list(csv.DictReader(f))
def draw():
    effects=[r for r in read('swap') if r['snr']=='80' and r['base']=='L' and r['part']=='T']
    gates={r['target']:r for r in read('material_pairs') if r['base']=='L' and r['metric']=='worst_gate'}
    assert len(effects)==len(gates)==12
    names=['四立方体','偏心高核','空心立方体','双立方体','交叉杆','渐变壳','弯曲高核','扭曲壳','螺旋管','开口环','弯曲渐变体','双介质薄片']
    keys=['four_cubes','eccentric_core_shell','hollow_cube','two_cubes','crossed_bars','graded_shell']+[f'conf{i:02d}' for i in range(6)]
    ink='#142e47';grey='#516a7d';teal='#007769';neg='#b43c26'
    v=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1130 868" role="img" aria-labelledby="title desc">',
       '<title id="title">12 件材料的细格误差分解与双波误差变化</title>',
       '<desc id="desc">相对同结构无学习残差的对照。前三项为归一化平方误差的减少量，末项为两种盲波归一化误差中较大者的减少量。</desc>',
       '<rect width="1130" height="868" fill="#fff"/>',
       '<g font-family="Inter,Arial,PingFang SC,Noto Sans CJK SC,sans-serif" style="font-variant-numeric:tabular-nums">']
    def text(x,y,s,c=ink,size=16,weight=400,align='start'):
        v.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}" fill="{c}">{s}</text>')
    def rect(x,y,w,h,color):
        v.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
    text(32,32,'PORT–MAXWELL     /     P5-v2       •       80 dB',teal,16,700)
    text(32,75,'学习体素内的结构，收益来自哪一步？',ink,29,700)
    text(32,109,'逐件比较 A 与 L，正值为改善，负值为退步。前三列共用同一刻度，末列单独计量。',grey,17)
    for x,label,unit in zip([290,523,756,989],['子格分配贡献','迭代均值贡献','细网总改善','双波最差项改善'],
          ['只换映射','只换父格均值','归一化误差平方差','max(H1 / 9, H2 / 12) 之差']):
        text(x,157,label,ink,19,650,'middle')
        text(x,182,unit,grey,14,400,'middle')
    for i,k in enumerate(keys):
        record=next(t for t in effects if t['target']==k)
        y=258+i*44+(44 if i>=6 else 0)
        if i in (0,6):
            rect(28,y-56,1074,33,'#edf4f6')
            text(42,y-33,'原组复演' if i==0 else '独立确认',ink,16,650)
        text(43,y+6,names[i],ink,17,500)
        values=[float(record[q]) for q in ('mapping_gain','iterate_gain','gain')]+[float(gates[k]['gain80'])]
        for j,n in enumerate(values):
            x=271+j*233
            c=neg if n<0 else teal
            width=abs(n)*(232 if j<3 else 67)
            rect(x-32,y-.6,131,1.2,'#e0e9eb')
            rect(x-.7,y-11,1.4,22,'#92aab4')
            rect(x if n>=0 else x-width,y-5.5,max(.65,width),11,c)
            text(x-39,y+6,f'{n:+.4f}' if j<3 else f'{n:+.3f}',c,15,600,'end')
    rect(28,813,1074,1.2,'#d9e7ed')
    text(32,842,'离线交叉重组取两条替换路径的平均。细网材料更准时，较差的那组留出波仍可能退步。',grey,16)
    v.append('</g></svg>')
    out=Z/'figures';out.mkdir(exist_ok=True)
    (out/'material_effects.svg').write_text('\n'.join(v)+'\n')
if __name__=='__main__':draw()
