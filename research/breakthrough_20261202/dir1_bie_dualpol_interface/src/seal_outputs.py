"""Sign off complete case panels before independent evaluation starts."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import time

from prepare_observations import TASK, load, write


METHODS=('bie','soft_cie','nie','dbim')
EXPECTED={'H':5,'F':5,'N':64}
BIE_REVISION='bie_dense_spline_v2'


def inspect_group(root, group):
    folder=root/'online_predictions'
    inputs=sorted((root/'online_input').glob(f'{group}*.npz'))
    eligible,missing,bad=[],[],[]
    if len(inputs)!=EXPECTED[group]:
        raise ValueError(f'Expected {EXPECTED[group]} {group} acquisitions, found {len(inputs)}')
    if group=='N':
        released=json.loads((root/'FRESH_READY.json').read_text())
        if not released['completed_all'] or set(released['ready_aliases'])!={p.stem for p in inputs}:
            raise ValueError('The full fresh observation cohort has not been released.')
    for source in inputs:
        dual='train_te' in load(source)
        options=('tm','dual') if dual else ('tm',)
        for mode in options:
            for method in METHODS:
                path=folder/source.stem/f'{method}_{mode}'
                trace=path/'trace.json'
                if not trace.is_file():
                    missing.append(str(path.relative_to(root)))
                    continue
                record=json.loads(trace.read_text())
                selected=record.get('selected_audit')
                if selected is None or not (path/'selected.npz').is_file():
                    bad.append(str(path.relative_to(root)))
                    continue
                expected_budget=30 if group=='N' else 45
                if record['selected_wall_s']>expected_budget or record['wall_budget_s']!=expected_budget:
                    raise ValueError(f'Invalid wall selection at {path}')
                if record['method']!=method:
                    raise ValueError(f'Incorrect method identity at {path}')
                if method=='bie' and record.get('method_revision')!=BIE_REVISION:
                    raise ValueError(f'Obsolete curve admissibility at {path}')
                eligible.append(dict(acquisition=source.stem,mode=mode,method=method,
                                     selected_audit=selected,selected_wall_s=record['selected_wall_s'],
                                     stop=record['stop'],trace=str(trace.relative_to(root))))
    return dict(group=group, bie_revision=BIE_REVISION, epoch_utc=time(),
                observation_count=len(inputs), complete=len(eligible),
                missing=missing, no_candidate=bad,
                stop_reasons=dict(Counter(x['stop'] for x in eligible)), lanes=eligible)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('group',choices=tuple(EXPECTED))
    cli.add_argument('--run',type=Path,default=TASK/'run')
    args=cli.parse_args()
    proof=inspect_group(args.run,args.group)
    if proof['missing']:
        print(f"{args.group}: {proof['complete']} complete, {len(proof['missing'])} pending")
        raise SystemExit(1)
    destination=args.run/f'SEALED_PREDICTIONS_{args.group}.json'
    if destination.exists():
        prior=json.loads(destination.read_text())
        if prior['complete']!=proof['complete'] or prior['lanes']!=proof['lanes']:
            raise ValueError('A sealed selection ledger changed.')
    else:
        write(destination,proof)
    print(f"{args.group}: {proof['complete']} complete, {len(proof['no_candidate'])} no eligible candidate")


if __name__=='__main__':
    main()
