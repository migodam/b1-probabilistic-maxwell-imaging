"""Offline cross-check against saved parent tables. Run with parent study trees mounted."""
from pathlib import Path
from solve_rf import HERE,write
import csv,gzip,json
import numpy as np

root=HERE.parents[2]
audit=root/'research/port_maxwell_full_audit_remediation_20261211/evidence'
hw=root/'research/port_maxwell_hardware_bench_20261209/results'
touch=root/'.artifacts/port_maxwell_hardware_bench_20261209/touchstone'
with gzip.open(hw/'frequency_evidence.json.gz') as f: base=json.load(f)
with (HERE/'results.csv').open() as f: rows=list(csv.DictReader(f))
keep=[]
old={}
for key in ('c_c2_endpoints','c_c2_phasor_endpoints','c_array_endpoints'):
    for r in csv.DictReader((audit/(key+'.csv')).open()):
        if 'array' in key:
            if r['model']!='finite_characterized' or r['n']!='64' or r['range']!='wide' or r['diag_states']!='2':
                continue
            y,w=r['diff_y_pct'],r['holdout_pct']
        else:
            if r['board']!='ideal' or r['noise_repeat']!='0' or r['method']!='iid_characterized':continue
            y,w=r['absolute_s_pct'],r['holdout_new_pct']
        rec=dict(observation_id=r['observation_id'],source=key,parameter_pct=float(y),held_pct=float(w),
                 historical_seconds=r['wall_seconds'],target_success=r.get('target_success',''))
        keep.append(rec)
        old[r['observation_id']]=rec
write(keep,HERE/'parent_contracts.csv')
diff=[]
for r in rows:
    if r['nominal']!='1' or r['noise_multiplier']!='1':continue
    family=r['family'];obs=r['observation_id'];m=r['method'];k=int(r['bin'])
    errs=[]
    if family.startswith('board') and m=='native_gls':
        if obs in base:
            q=base[obs]['live_chart']
            held=q['holds'];param=q['delta_q_y']
        else:
            q=json.loads((touch/('n'+r['n'])/'regime_ii/score.json').read_text())
            held=q['independent'];param=q['delta_q_y']
        for j in range(1,4):
            errs.append(abs(float(r[f'hold{j}_pct'])-held[f'X{j}']['raw_full']['per_frequency_pct'][k]))
        errs.append(abs(float(r['parameter_pct'])-param['per_frequency_pct'][k]))
    elif (family=='C2' and m=='sp_sdp') or (family=='array64' and m=='native_ring'):
        for key in ('held_pct','parameter_pct'):
            errs.append(abs(float(r['archive_'+key])-old[obs][key]))
            if m=='native_ring':
                errs.append(abs(float(r['native_raw_'+key])-old[obs][key]))
    if errs:diff.append(dict(family=family,source=obs,frequency_ghz=r['frequency_ghz'],max_abs_pp=max(errs)))
write(diff,HERE/'parent_checks.csv')
for f in sorted(set(r['family'] for r in diff)):
    vals=[r['max_abs_pp'] for r in diff if r['family']==f]
    print(f,len(vals),max(vals))
