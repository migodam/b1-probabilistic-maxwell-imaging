"""Consolidate high-precision checks and square-root residuals without replacing raw scores."""
from solve_rf import HERE,write
import csv

def flag():
    with (HERE.parent/'evidence/rf_unstable.csv').open() as f:
        bad={(r['id'],r['idx'],r['method']):r for r in csv.DictReader(f)}
    marked=[]
    with (HERE/'results.csv').open() as f:
        for row in csv.DictReader(f):
            if row['family']!='C2':continue
            key=(row['observation_id'],row['idx'],row['method'])
            root_bad=float(row['root_residual'])>1.e-6
            if key not in bad and not root_bad:continue
            issue=bad.get(key,{})
            marked.append(dict(observation_id=key[0],idx=key[1],method=key[2],
                graph=row['graph'],noise_multiplier=row['noise_multiplier'],
                parameter_status='invalid',root_residual=row['root_residual'],
                reason='_'.join(k for k,flag in [('root_residual',root_bad),('scattering_condition',key in bad)] if flag),
                condition=issue.get('condition'),reported_pct=row['parameter_pct'],
                high_precision_saved_root_pct=issue.get('high_precision_saved_root_pct')))
    write(marked,HERE/'invalid_readouts.csv')
    print(len(marked),'DUT readouts not eligible for ranking')

if __name__=='__main__':flag()
