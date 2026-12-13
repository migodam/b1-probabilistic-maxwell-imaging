"""Static gallery of all native-grid primary estimates and exact small-cohort success tables."""
from figures import *
import json
def render():
    rows=read('grade_primary/results')
    buckets=[]
    for i in range(1,13):
        block=pick(rows,obj=i)
        z=block[0];e=int(z['eps']);b=int(z['batch']);j=int(z['row'])
        v=np.load(ROOT/'primary'/f'i{i}_q300_e{e}.npz')['x']
        estimates=[v.flatten()]
        table=[]
        for m in ARMS:
            c=pick(block,method=m)[0]
            estimates.append(np.load(ROOT/'fit_primary'/(stem(b,m,'F16')+'.npz'))['x'][j])
            table.append([names[m]]+[float(c[k]) for k in ['fine_rel','fine_iou','H1','H2','passed']])
        buckets.append(dict(title=f'{i:02d}    εᵣ = {e}    '+['L 形','双空腔','偏心核','交叉通孔'][j],
                             v=[np.round(u,5).tolist() for u in estimates],table=table))
    cm=[mpl.colors.to_hex(material(i/255)) for i in range(256)]
    cells=list(csv.DictReader((HERE/'evidence/cells.csv').open()))
    js=json.dumps([buckets,cm,[[c[k] for k in ['q','eps','snr','method','passed','waves']] for c in cells]],ensure_ascii=False,separators=(',',':'))
    (HERE/'viewer.html').write_text((HERE/'viewer.in').read_text().replace('VOLUME_DATA',js))
if __name__=='__main__':render()

