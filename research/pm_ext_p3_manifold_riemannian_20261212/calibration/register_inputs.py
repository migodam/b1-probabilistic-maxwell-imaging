"""Expand all condition IDs for the host handbook, without modifying it."""
from solve_rf import write,HERE,INPUT,conditions

rows=[]
for p in sorted(INPUT.glob('*.npz')):
    if p.stem.endswith('_truth'):continue
    seen=set()
    for ident,*_ in conditions(p):
        k=(ident['graph'],ident['noise_multiplier'])
        if k in seen:continue
        seen.add(k)
        family=ident['family']
        F=('pmhw09_n'+str(ident['n']) if family.startswith(('board','fault')) else family)
        name='pm3rf_'+p.stem+'__'+k[0]+'_x'+str(k[1])
        version='原噪声' if k[1]==1 else '母噪声乘 '+str(k[1])
        rows.append(dict(dataset='pm_p3_rf_20261212',object_id=F+'_dut'+str(ident['dut']),
            observation_id=name,version=version+'，'+k[0],path='inputs/'+p.name,
            parent_or_note='原 ID '+p.stem+'。同 DUT 跨频和故障配对，按 conditions 取标准及目标波。'))
assert len(rows)==len(set(r['observation_id'] for r in rows))
write(rows,HERE/'OBSERVATIONS.csv')
print(len(rows),len(set(r['object_id'] for r in rows)))
