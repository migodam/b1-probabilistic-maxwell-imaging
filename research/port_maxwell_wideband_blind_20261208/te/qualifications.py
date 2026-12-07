"""Write full-object qualification using all mandatory raw partitions."""
import json
from pathlib import Path

from geometry import CASES

HERE=Path(__file__).resolve().parent
EXPECTED=14
BOUND=.25


def main():
    native=json.loads((HERE/'grid_gate.json').read_text())
    parity=json.loads((HERE/'fixed_material_audit.json').read_text())
    rows={}
    for case in CASES:
        values={}
        for kind in ('te','tm'):
            name=f'{case}_{kind}'
            r=parity[name]
            fvm=native['last_step_max'][name]
            full=max((v['fine_vie_minus_fvm_sigma'] for v in r.values()),default=None)
            grid=max((v['vie_last_step_sigma'] for v in r.values()),default=None)
            ready=len(r)==EXPECTED
            passed=ready and max(fvm,full,grid)<=BOUND
            status='qualified' if passed else 'grid-unqualified' if ready else 'pending'
            values[kind]={'status':status,'partition_count':len(r),'native_max_sigma':fvm,
                          'vie_vs_reference_max_sigma':full,'vie_max_step_sigma':grid}
        rows[case]=values | {'paired_qualified':all(p['status']=='qualified' for p in values.values())}
    report={'expected_partitions':EXPECTED,'max_sigma_allowed':BOUND,'object':rows,
            'paired_qualified':sum(v['paired_qualified'] for v in rows.values())}
    (HERE/'qualification.json').write_text(json.dumps(report,indent=2)+'\n')
    for case,v in rows.items():
        print(case,v)


if __name__=='__main__':
    main()
