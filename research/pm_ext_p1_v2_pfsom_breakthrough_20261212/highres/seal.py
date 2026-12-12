"""Seal exactly the paired materials and wave forecasts before offline scoring."""
import argparse
from datetime import datetime,timezone
import json

from common import (HERE, OUT, RECEIPT, BUDGETS, package, prediction, np, read_json, write_json, applicable)


def cases():
    manifest = package()
    if manifest['missing'] or len(manifest['cases']) != 18:
        raise RuntimeError('完整评分需 18 份原始观测')
    for q in manifest['cases']:
        yield q, q['case'], .025
        if q['target'] in ('shell_e06', 'shell_e09'):
            for x0 in (.5,1.5):
                yield q, q['case']+f'_init{int(100*x0):03}', x0


def seal(methods):
    assert len(methods) >= 2 and methods[0] == 'dbim' and len(set(methods))==len(methods)
    if RECEIPT.exists():
        raise RuntimeError('签封已完成')
    files, pairs = [], []
    for q,case,initial in cases():
        first, master, device = None,None,None
        for method in applicable(methods,initial):
            p = prediction(case, method)
            with np.load(p,allow_pickle=False) as z:
                m = json.loads(str(z['meta']))
                assert m['input']==q and m['method']==method and m['run_id']==case
                assert m['initial']==initial and m['budgets']==list(BUDGETS)
                if first is None:
                    first, master, device = m['points'][0], z['x_path'][0], m['device']
                assert m['device']==device and np.array_equal(z['x_path'][0],master)
                assert first == m['points'][0]
                t = np.array([step['seconds'] for step in m['points']])
                assert np.all(np.diff(t)>=0) and np.isfinite(t).all()
                indices = np.searchsorted(t,list(BUDGETS.values()),side='right')-1
                assert np.array_equal(z['indices'],indices)
                unique = np.unique(indices[indices>=0])
                assert np.array_equal(z['unique'],unique)
                for key,shape in (('h1',(4,24,2,4)), ('h2',(24,4,4)), ('s_fit',(4,16,16))):
                    assert z[key].shape==(len(unique),*shape) and np.isfinite(z[key]).all()
                assert max(v['state'] for v in m['trials']) <= 1.e-5
                assert max(v['original'] for v in m['forecasts']) <= 1.e-5
                files.append(str(p.relative_to(OUT)))
        pairs.append(dict(case=case, initial=initial, entry_s=first['seconds'],
                          host=device['hostname'], device=device.get('gpu',device['device'])))
    seal = dict(complete=True, methods=methods, budgets=list(BUDGETS), files=files,
                pairs=pairs, sealed_utc=datetime.now(timezone.utc).isoformat())
    write_json(RECEIPT,seal)
    write_json(HERE/'evidence'/RECEIPT.name,seal)
    print(f'已签封 {len(pairs)} 个条件、{len(files)} 份配对预测包')


def sealed():
    if not RECEIPT.exists():
        raise RuntimeError('请先完成全部签封')
    data = read_json(RECEIPT)
    if not data['complete']:
        raise RuntimeError('签封不完整')
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods',nargs='+',default=['dbim','root','actroot'])
    seal(parser.parse_args().methods)


def both_sealed():
    """The two cohorts must both be complete before opening the scoring vault."""
    primary=sealed()
    extra=read_json(OUT/'extend_seal.json')
    assert len(primary['files'])==extra['primary_files']==62 and extra['complete']
    assert float(extra['wall_s'])==300.
    expected=set()
    for rel in primary['files']:
        with np.load(OUT/rel,allow_pickle=False) as z:
            m=json.loads(str(z['meta']))
        if m['initial']==.025 and m['status']<=0 and m['seconds']<300.:
            expected.add('extend/'+(OUT/rel).name)
    assert expected==set(extra['files']) and all((OUT/name).exists() for name in expected)
    return primary,extra
