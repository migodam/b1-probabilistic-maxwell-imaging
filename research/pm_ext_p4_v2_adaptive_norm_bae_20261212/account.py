"""Time, resource and hard-stop totals by instrument and solver. No optimizer imports."""
from assess import *
from collections import Counter
def publish():
    items=[]
    def add(stage,n,device,wall,*,cpu=None,peak=None,defect=None,rhs=None,stop='',reused=False):
        items.append(dict(stage=stage,n=n,device=device,wall=float(wall) if not reused else 0.,cpu=cpu,
                          peak=peak,stop=stop,rhs=rhs,defect=defect,reused=int(reused)))
    for p in sorted((OUT/'image').glob('*.npz')):
        key,method,arm=p.stem.rsplit('_',2)
        with np.load(p) as z:
            src={'z':'null','n':'A','c':'C'}[key[0]]
            add(src+'_'+method+'_'+arm,int(z['n']),str(z['device']),z['wall']+z['prediction_wall']+z.get('gate_wall',0.),
                cpu=float(z['cpu']),peak=int(z['peak']),rhs=int(z['cost'][2]+z['prediction_cost'][2]),
                stop=str(z['stops'][-1]),defect=max(z['cost'][3],z['prediction_cost'][3]),reused=bool(z['reused'] or z.get('saved',False)))
            if 'coarse_cost' in z:
                c=z['coarse_cost'];add('A_project',int(z['n']),str(z['device']),c[0],defect=c[3],rhs=c[2])
    for r in read(RESULTS/'development.csv'):
        add('development',12,r.get('device','NVIDIA L4'),r['wall'],peak=int(r['peak']),defect=float(r['max_defect']),stop=r['stops'].split('/')[-1])
    for r in read(RESULTS/'innovation.csv'):
        add('spectrum',int(r['n']),r.get('device','NVIDIA L4'),r['wall'],peak=int(r['gpu_mem']),cpu=float(r['cpu']),defect=float(r['forward_defect']))
    for p in sorted((OUT/'paths').glob('*.npz')):
        with np.load(p) as z:
            add('path'+str(int(z['q'])),int(p.name[1:3]),str(z['device']),z['wall'],cpu=float(z['cpu']),defect=z['cost'][3])
    for p in sorted((OUT/'a1').glob('*.npz')):
        with np.load(p) as z:
            for m in ('x','scalar','BAE'):
                c=z[m+'_cost']
                add('fixed',int(p.name[1:3]),str(z['device']),z[m+'_wall'],peak=int(z['gpu']),defect=c[3],rhs=c[2])
    for p in sorted((OUT/'decisions').glob('*.npz')):
        with np.load(p) as z:
            add('gate' if p.name.startswith('n') else 'null_gate',int(p.name[1:3]) if p.name.startswith('n') else 12,
                'cpu',z['detector_s'],cpu=float(z['cpu_detector']))
    for p in sorted((OUT/'refine').glob('*.npz')):
        k,m,a=p.stem.rsplit('_',2)
        with np.load(p) as z:
            src={'z':'null','n':'A','c':'C'}[k[0]]
            add(src+'_'+m+'_'+a,int(z['n']),str(z['device']),z['wall']+z['prediction_wall'],
                cpu=float(z['cpu']),peak=int(z['peak']),rhs=int(z['cost'][2]+z['prediction_cost'][2]),
                stop=str(z['stops'][-1]),defect=max(z['cost'][3],z['prediction_cost'][3]),reused=bool(z['saved']))
    for p in sorted((OUT/'fresh'/'image').glob('*.npz')):
        k,m,a=p.stem.rsplit('_',2)
        with np.load(p) as z:
            add('fresh_'+a,12,str(z['device']),z['wall']+z['prediction_wall'],
                cpu=float(z['cpu']),peak=int(z['peak']),rhs=int(z['cost'][2]+z['prediction_cost'][2]),
                stop=str(z['stops'][-1]),defect=max(z['cost'][3],z['prediction_cost'][3]),reused=bool(z.get('saved',False)))
    for p in sorted((OUT/'fresh'/'vault').glob('*.npz')):
        with np.load(p) as z:add('fresh_simulation',24,str(z.get('device','NVIDIA L4')),z['wall'],defect=z['cost'][3],rhs=z['cost'][2])
    for p in sorted((OUT/'fresh'/'decisions').glob('*.npz')):
        with np.load(p) as z:add('fresh_gate',12,'cpu',z['detector_s'],cpu=float(z['cpu_detector']))
    for p in sorted((OUT/'four'/'image').glob('*.npz')):
        k,m,a=p.stem.rsplit('_',2)
        with np.load(p) as z:
            add('four_'+m+'_'+a,12,str(z['device']),z['wall']+z['prediction_wall'],
                cpu=float(z['cpu']),peak=int(z['peak']),rhs=int(z['cost'][2]+z['prediction_cost'][2]),
                stop=str(z['stops'][-1]),defect=max(z['cost'][3],z['prediction_cost'][3]),
                reused=bool(z['reused'] or z.get('saved',False)))
    for p in sorted((OUT/'four'/'vault').glob('u*.npz')):
        with np.load(p) as z:add('four_simulation',24,str(z.get('device','NVIDIA L4')),z['wall'],defect=z['cost'][3],rhs=z['cost'][2])
    for p in sorted((OUT/'four'/'decisions').glob('*.npz')):
        with np.load(p) as z:add('four_gate',12,'cpu',z['detector_s'],cpu=float(z['cpu_detector']))
    for p in sorted((OUT/'limits').glob('*.npz')):
        with np.load(p) as z:add('low_phase',0,'cpu',z['wall'],cpu=float(z['cpu']))
    rows=[]
    for key in sorted(set((r['stage'],r['n'],r['device']) for r in items)):
        group=[r for r in items if key==(r['stage'],r['n'],r['device'])]
        block=[x for x in group if not x['reused']]
        take=lambda k:[q[k] for q in block if q[k] is not None]
        c=Counter(y['stop'] for y in block)
        rows.append(dict(stage=key[0],n=key[1],device=key[2],count=len(group),computed=len(block),
                   wall_sum=sum(take('wall')),wall_median=np.median(take('wall')) if block else '',
                   fit_cpu_sum=sum(take('cpu')) if take('cpu') else '',rhs=sum(take('rhs')) if take('rhs') else '',
                   peak_torch_mib=max(take('peak'))/2**20 if take('peak') else '',
                   max_defect=max(take('defect')) if take('defect') else '',
                   limit=c['limit'],relative=c['relative'],stationary=c['stationary'],search=c['line_search']))
    csvout('resources',rows)
    print('cost records',len(items),'device groups',len(rows))
if __name__=='__main__':publish()
