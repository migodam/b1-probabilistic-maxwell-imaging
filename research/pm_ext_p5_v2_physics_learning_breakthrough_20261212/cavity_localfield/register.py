"""Static observation ledger. No measurements or outcomes required."""
from pathlib import Path
import csv
here=Path(__file__).resolve().parent
ids=[(new,i,('p5lf' if new else 'pmpc09')+f'_3d_{i+1:02}') for new in (False,True) for i in range(6)]
group='pm_p5_v2_closed_localfield_confirmation_20261213'
legacy='pm_highq_parasitic_20261209_closed_modal'
rows=[]
for new,i,obj in ids:
    root='.artifacts/'+(f'{here.parent.name}/cavity_localfield/confirmation' if new else 'port_maxwell_highq_parasitic_20261209/closed_modal')
    prefix='confirmation' if new else 'closed_modal'
    for k in ('p4_k20_s75_r2_l1','h1','h2'):
        fit=k.startswith('p4')
        source='legal.npz' if fit else 'sealed.npz'
        rows.append(dict(family=group if new else legacy,object_id=obj,
             observation_id='/'.join((obj,prefix,k)),condition=k,
             author='Inv_SLAM 2026-12-13 新种子 fresh 生成器' if new else 'Inv_SLAM 2026-12-09 寄生口母体与高 Q 闭腔',
             exposure='本轮首次确认，已评分后不得复用为盲测' if new else '已曝光，仅复演',
             legal='仅入带求解' if fit else '仅封存后评分',
             path=root+'/'+source,index=i,key='y' if new and fit else k+'_raw',
             frequency_GHz=3.36 if k=='h2' else 3.,complex_count=200 if fit else 8 if k=='h1' else 80,
             nominal_codes=('code' if new else 'p4_code[:20]') if fit else ('h2_code 在裸阵封存后' if k=='h2' else '直通'),
             seed=14583200+i if new else '',template=i%4 if new else ''))
with (here/'observations.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
print(len(rows),'registered observations')
