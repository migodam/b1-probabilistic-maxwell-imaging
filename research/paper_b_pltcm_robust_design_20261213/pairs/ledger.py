"""Collect measured wall time, CPU time and maximum per-process RSS without counting nested stages twice."""
from pair_core import *
import csv
def main():
    rows=[]
    for stage,path in [
        ('assembly','assembly.csv'),('search','search_cost.json'),('transfer','transfer_total.json'),
        ('restart','extended_cost.json'),('metal','metal_total.json'),('triangle','decomposition_cost.json'),
        ('readout','readout_cost.json'),('extra assembly','additional_assembly.csv'),
        ('extra search','additional_search_cost.json'),('extra transfer','additional_transfer_cost.json'),
        ('risk','risk_cost.json'),('verify','check.json')]:
        if path.endswith('.csv'):
            with (D/path).open() as fp:parts=list(csv.DictReader(fp))
        else:parts=[json.loads((D/path).read_text())]
        rows.append(dict(stage=stage,source=path,sec=sum(float(r['sec']) for r in parts),
                         cpu=sum(float(r['cpu']) for r in parts),MiB=max(float(r['MiB']) for r in parts)))
    last=dict(stage='total',source='',sec=sum(r['sec'] for r in rows),cpu=sum(r['cpu'] for r in rows),
              MiB=max(r['MiB'] for r in rows))
    d.table(D/'costs.csv',rows+[last])
    print(last)
if __name__=='__main__':main()

