"""Measured sections; for methods sharing a fit the cumulative time is in results.csv."""
from study import *
def run():
    rows=[]
    def add(name,q,s='sec',c='cpu',ram='MiB',note=''):
        q=list(q)
        def total(k):return sum(float(x[k]) for x in q)
        rows.append(dict(stage=name,count=len(q),wall_sum=total(s),cpu_sum=total(c),
                    peak_process_MiB=max([float(x[ram]) for x in q if ram in x]+[0.]) or '',scope=note))
    def fromfiles(folder,pattern):
        for p in sorted((WORK/folder).glob(pattern)):
            with np.load(p) as q:yield {k:float(q[k]) for k in ('sec','cpu','MiB')}
    add('16-cube forward',fromfiles('waves','*.npz'),note='273 multi-source solves of ten targets, includes assembly, excludes noise packing')
    add('8-cube nominal model and tangent',fromfiles('nominal','*.npz'),note='eight hardware setups, four tones each')
    raw=cb.csvread(DATA/'all_estimates.csv')
    for key in ('zero','soft','sphere','continuation','VPD','restart'):
        add(key,[r for r in raw if r['method']==key and r['budget']=='48'],note='separate 48 budget fit, excludes shared operator loads')
    if any(r['budget']=='144' for r in raw):
        add('long repeats',[r for r in raw if r['budget']=='144'],note='complete repeats from the prescribed start')
    for name in ['score','directions','diagnostics']:add(name,[read(WORK/'logs'/(name+'.json'))])
    add('inverse differentiation',cb.csvread(DATA/'inverse_checks.csv'))
    add('edge FEM',cb.csvread(HOME/'em/costs.csv'),'all_wall_s','all_cpu_s','peak_mib','12 layout by level blocks, no mesh generation')
    correction=[]
    for p in sorted((WORK/'em').glob('S?_C*.npz')):
        with np.load(p) as f:t=json.loads(str(f['meta']))
        correction.append(dict(matrix=p.name,sec=t.get('elapsed_s',t['solver_elapsed_s']),cpu=t.get('cpu_s',t['solver_cpu_s']),
                   MiB=t.get('peak_mib',t['solver_peak_mib']),residual=t['residual'],energy=t['energy_error'],
                   reciprocity=t['reciprocity'],real_min=t['real_min'],two_background=t.get('two_background_error','')))
    assert len(correction)==96
    record('corrected_fields.csv',correction)
    add('static correction',correction,note='after mesh and patch preparation, 16-cube costs use solve section')
    add('static derivative differences',cb.csvread(DATA/'charge_derivatives.csv'))
    add('integral metal levels',fromfiles('spectra','matching_*.npz'))
    add('fixed spectra',list(fromfiles('spectra','*_plan.npz'))+list(fromfiles('spectra','*_original.npz')))
    add('all code search',[read(p)[0] for p in (WORK/'spectra').glob('*_checks.json')],note='per background, shared across three assembly assumptions')
    add('further dual searches',[read(p) for mask in ('*_mix.json','*_joint_extra.json') for p in (WORK/'spectra').glob(mask)])
    if (DATA/'rescan.csv').exists():
        add('independent quadratic rescan',list({(r['solver'],r['background']):r for r in cb.csvread(DATA/'rescan.csv')}.values()))
    record('costs.csv',rows)
    for q in rows:print(q['stage'],q['count'],round(q['wall_sum'],2),round(q['cpu_sum'],2))
if __name__=='__main__':run()
