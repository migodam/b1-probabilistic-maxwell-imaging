"""Paired post-seal comparison. Read only the supplementary summary, never a measurement."""
from pathlib import Path
from html import escape
import csv,math

P=Path(__file__).resolve().parent
INK='#162f4b'
SLATE='#50677d'
GRAY='#687d8f'
GREEN='#00806f'
VIOLET='#8655b2'
GOLD='#c67518'
GRID='#dde6ed'


def chart():
    with (P/'distances.csv').open() as f:
        data={(r['material'],r['channel'],int(r['db']),r['stage']):r for r in csv.DictReader(f)}
    assert len(data)==300
    names=sorted(set(q[0] for q in data))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1470 1050" role="img" aria-labelledby="title desc">',
         '<title id="title">固定细节缺失时只允许周围介质补偿</title>',
         '<desc id="desc">六个独立材料的未补偿、切线和真实全波补偿误差，及已知装配和两假设时的等先验理想错误率。不是盲成像成功率。</desc>',
         '<style>text{font-family:Inter,"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif}</style>']
    def text(x,y,s,z=18,color=INK,w=450,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{z}" font-weight="{w}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>')
    def rect(x,y,width,height,fill,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{r}" fill="{fill}"/>')
    def line(x,y,x1,y1,color=GRID,w=1):
        svg.append(f'<line x1="{x}" x2="{x1}" y1="{y}" y2="{y1}" stroke="{color}" stroke-width="{w}"/>')
    def marker(stage,x,y):
        if stage=='base':
            svg.append(f'<circle cx="{x}" cy="{y}" r="6.2" fill="white" stroke="{GRAY}" stroke-width="3"/>')
        elif stage=='linear':
            svg.append(f'<path d="M{x-7} {y}l7 -7l7 7l-7 7Z" fill="{VIOLET}"/>')
        elif stage=='first':
            rect(x-5,y-5,10,10,GOLD,1)
        else:
            svg.append(f'<circle cx="{x}" cy="{y}" r="6.8" fill="{GREEN}" stroke="white" stroke-width="1.2"/>')
    def value(name,key,db=70,stage='final',col='rms_sigma'):
        return float(data[name,key,db,stage][col])
    def fmt(v):
        if abs(v)>=1.e4 or (abs(v)>0 and abs(v)<.001):
            return f'{v:.2e}'
        return f'{v:.3g}'
    rect(0,0,1470,1050,'#f4f8fb')
    text(50,55,'保持细节缺失，只允许周围宿主改变',34,INK,720)
    text(50,94,'已知装配与宿主的离线补偿试验    /    上图为 70 dB 的干净波差，以实分量噪声标准差归一，横轴对数刻度，越靠左越小。',20,SLATE)
    rect(40,119,1390,518,'white',15)
    stages=['base','linear','first','final']
    for j,(stage,label) in enumerate(zip(stages,['未补偿宿主','首步切线预测','首步实际全波','带内接受的最终全波'])):
        x=174+279*j
        marker(stage,x,158)
        text(x+16,165,label,19)
    for j,name in enumerate(names):
        y=250+j*55
        if j%2==1:
            rect(57,y-24,1356,48,'#f7fafc',4)
        text(68,y+6,name,18,INK,600)
    for j,(key,title) in enumerate([('fit','拟合带内    960 复键'),('h1','隐藏接收    768 复键'),('h2','4.60 GHz    240 复键')]):
        left=179+419*j
        width=304
        scale=[value(name,key,stage=s) for s in stages for name in names]
        lower=math.floor(math.log10(max(min(scale),1.e-12)))
        upper=math.ceil(math.log10(max(max(scale),1.e-11)))
        if upper==lower:
            upper+=1
        def position(v):
            return left+(math.log10(max(v,1.e-12))-lower)*width/(upper-lower)
        text(left+width/2,208,title,19,INK,620,'middle')
        text(left+width+44,208,'终态',16,GREEN,600,'middle')
        for k in range(lower,upper+1,max(1,math.ceil((upper-lower)/5))):
            x=position(10.**k)
            line(x,223,x,554,GRID if k!=0 else '#a9c2cf',1.5)
            text(x,581,f'{10.0**k:g}',15,SLATE,450,'middle')
        for q,name in enumerate(names):
            y=250+q*55
            coords=[(position(value(name,key,stage=s)),y+dy) for dy,s in zip((-10,10,10,-10),stages)]
            for a,b in ((0,3),(1,2)):
                line(*coords[a],*coords[b],'#b1c2cc',2.4)
            for s,(x,yy) in zip(stages,coords):
                marker(s,x,yy)
            text(left+width+45,y+6,fmt(value(name,key)),17,GREEN,640,'middle')
    text(69,615,'每行上方比较未补偿与终态，下方比较首步切线与同一步实际全波。80 dB 的 RMS 与 D 均为 70 dB 的 √10 倍。',17,SLATE)
    rect(40,656,1390,277,'white',15)
    text(68,697,'终态的整体马氏距离 D 与二择一错误率',23,INK,630)
    for j,name in enumerate(names):
        center=360+185*j
        text(center,739,name,18,INK,600,'middle')
    labels=[('fit',70,'D','带内 D    70 dB'),('joint',70,'D','三组合并 D    70 dB'),
            ('joint',70,'log10_bayes','合并 log₁₀ Pₑ    70 dB'),('joint',80,'log10_bayes','合并 log₁₀ Pₑ    80 dB')]
    for i,(k,db,metric,label) in enumerate(labels):
        y=777+i*40
        if i%2==0:
            rect(57,y-25,1356,36,'#f2f7fa',6)
        text(68,y,label,18,SLATE)
        for j,name in enumerate(names):
            text(360+185*j,y,fmt(value(name,k,db,col=metric)),18,INK,520,'middle')
    text(49,978,'Pₑ = Φ(−D / 2) 仅适用于等先验、两个固定候选、装配完全已知且各实分量噪声独立的高斯模型。',20,INK,600)
    text(49,1015,'局部补偿给出最小波差的一个上界。该错误率不能外推到盲成像，也不能据此证明不可辨识。两档噪声共享标准样本。',18,SLATE)
    svg.append('</svg>')
    (P/'comparison.svg').write_text('\n'.join(svg)+'\n')


if __name__=='__main__':
    chart()
