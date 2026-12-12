"""Self-contained, shared-coordinate slice viewer. No image interpolation or remote assets."""
from draw import labels, read, colors, plt, matplotlib
from common import *
from score_imaging import verify
from seal_imaging import path
import base64

def encode(a):
    return base64.b64encode(a.astype('<f4').tobytes()).decode('ascii')
def atlas():
    verify()
    rows=read('imaging.csv')
    db=[]
    titles=['空心立方体','四立方体','偏心核壳','空心立方体','双立方体','交叉棒','渐变壳']
    for title,(t,k) in zip(titles,CASES):
        states=[dict(name='独立参考',color='#203d61',n=24,data=[encode(load(H/'vault'/f'{t}.npz')['x_fine'])])]
        for a,lbl in [('cayley','原 Cayley'),('cayley_cross','Cayley 换支'),('siegel_cross','Siegel 跨频'),('pm','一步法')]:
            if a=='cayley_cross' and k!=80:continue
            r=[q for q in rows if q['method']==a and q['target']==t and int(q['snr_db'])==k]
            assert len(r)==2
            states.append(dict(name=lbl,color=colors[a],n=12,data=[encode(x) for x in load(path(a,t,k))['x']],
                         score=[[float(q[v]) for v in ('rel_l2','iou_30','h1_sigma','h2_sigma')] for q in r]))
        proj=load(H/'vault'/f'{t}.npz')['x_projected']
        cuts=[12 if t in ('hollow_cube','eccentric_core_shell','graded_shell') else
            2*int(np.argmax(np.sum(proj**2,axis=tuple(i for i in range(3) if i!=j)))) for j in range(3)]
        db.append(dict(label=f'{title} · {k} dB',states=states,cuts=cuts,vector=f'figures/{t}_{k}.pdf'))
    lut=[matplotlib.colors.to_hex(plt.get_cmap('magma')(i)) for i in range(256)]
    html=(D/'atlas_template.html.in').read_text()
    (D/'atlas.html').write_text(html.replace('__LUT__',json.dumps(lut)).replace('__DATA__',json.dumps(db,ensure_ascii=False)))
if __name__=='__main__':atlas()
