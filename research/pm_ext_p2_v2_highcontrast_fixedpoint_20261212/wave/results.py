"""All primary comparisons are symmetric tests in both residuals."""
from pathlib import Path
import csv,collections
import numpy as np
D=Path(__file__).resolve().parents[1]
ROOT=D/'results'
def rows(name):
    return list(csv.DictReader((ROOT/name).open()))
def save(name,table):
    with (ROOT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader();w.writerows(table)
def summarize():
    table=[]
    for file in ['l4.csv','aa.csv','aa24.csv']:
        groups=collections.defaultdict(list)
        for r in rows(file):
            method=r['method'] if file=='l4.csv' else 'AA'+r['mem']+'-'+r['shift']
            key=r['case'],int(r['matched']),method
            assert int(r['passed'])==int(max(float(r['physical']),float(r['loaded']))<1e-8)
            assert float(r['fft_check'])<1e-11
            groups[key].append(r)
        for (case,matched,method),trace in groups.items():
            r=trace[-1]
            assert np.all(np.diff([int(t['step']) for t in trace])>0)
            assert sum(int(t['passed']) for t in trace)<=1
            t=float(r['setup_s'])
            dt=float(r['elapsed_s']) if 'elapsed_s' in r else t+float(r['solve_s'])
            table.append(dict(case=case,matched=matched,n=r['n'],method=method,steps=int(r['step']),
               pass_both=int(r['passed']),loaded=float(r['loaded']),physical=float(r['physical']),
               current_rel=float(r['current_error']),setup=t,total=dt,diagnostic=float(r.get('eig_s',0)),
               direct=r.get('direct_s',''),n_check=len(trace),worst_column=r.get('worst',''),
               fov=r.get('fov',''),gap=r.get('gap',''),source=file))
    assert len(table)==36
    for row in table:
        b=next(t for t in table if t['case']==row['case'] and t['matched']==row['matched'] and t['method']=='DR')
        row.update(step_factor=b['steps']/row['steps'] if row['pass_both'] else '',
                   time_factor=b['total']/row['total'] if row['pass_both'] else '')
    save('forward.csv',table)
    print('N',len(table))
    for method in ['DR','scalar-DR','block-DR','block-I','block-small','block-Z','AA6-unit','AA6-Z','AA24-Z']:
        data=[r for r in table if r['method']==method]
        print(method,*[r['steps'] if r['pass_both'] else '-' for r in data],
              'steps ratio',*[round(r['step_factor'],2) for r in data if r['pass_both']],
              'T',*[round(r['total'],3) for r in data])
if __name__=='__main__':summarize()
