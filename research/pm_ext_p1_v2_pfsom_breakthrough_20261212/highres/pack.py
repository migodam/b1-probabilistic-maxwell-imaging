"""Build a small self-contained legal-only Colab ZIP. No truth paths."""
import argparse
from zipfile import ZipFile, ZIP_DEFLATED

from common import (ROOT, V2, HERE, OUT, TRAIN, NORMAL_DATA, HIGH_DATA, NORMAL, STRONG,
                    RECEIPT, RESULT, STUDY, np, write_json, write_npz, package)

SOURCES = {
    STUDY: ('physics.py', 'contract.py', 'reconstruct.py', 'material_polish.py', 'mps_physics.py'),
    'port_maxwell_gpu_fresnel_20261207': ('refine/kernel3.py',),
    'port_maxwell_parasitic_ceiling_break_20261209': ('design.py', 'network.py'),
    V2 + '/highres': ('common.py', 'device.py', 'run.py', 'online.py', 'extend.py', 'grouped.py'),
}


def prepare(partial=False):
    if RECEIPT.exists():
        raise RuntimeError('封存后不可更改训练清单')
    base = NORMAL_DATA / 'legal' / 'design.npz'
    with np.load(base, allow_pickle=False) as z:
        assert int(z['n']) == 12 and int(z['n_truth']) == 24
        gamma = z['gamma']
    with np.load(HIGH_DATA / 'legal' / 'design.npz', allow_pickle=False) as z:
        assert np.array_equal(gamma, z['gamma']) and int(z['n']) == 12
    assert gamma.shape == (5, 24, 12)
    entries, missing = [], []
    payload = {}
    for target, snr in NORMAL + STRONG:
        high = (target, snr) in STRONG
        key = f'{target}_{snr}'
        path = (HIGH_DATA if high else NORMAL_DATA) / 'legal' / f'{target}.npz'
        if not path.exists() and high:
            missing.append(key)
            continue
        with np.load(path, allow_pickle=False) as z:
            wave = z[f'coded_{snr}']
            sigma = float(z[f'coded_sigma_{snr}'])
        assert wave.shape == (4, 24, 4, 4) and np.isfinite(wave).all() and sigma > 0
        oid = (f'pm_p2_v2_3d_20261212_{target}_n24_70_coded' if high
               else f'pm_highres3d_20261211_{key}_coded')
        entries.append(dict(case=key, target=target, snr=snr, observation_id=oid,
                            high=high, upper=10. if high else 5.5))
        payload[key] = dict(wave=wave, sigma=sigma)
    if missing and not partial:
        raise FileNotFoundError(f'仍待采集 {missing}')
    TRAIN.mkdir(exist_ok=True, parents=True)
    # Never overwrite or add an array to a previous cohort silently.
    for key, data in [('design', dict(gamma=gamma)), *payload.items()]:
        p = TRAIN / (key+'.npz')
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                assert set(z.files) == set(data) and all(np.array_equal(z[k], v) for k,v in data.items())
        else:
            write_npz(p, **data)
    names = ['design.npz', *(f'{k}.npz' for k in payload)]
    manifest = dict(cases=entries, missing=missing, files=names)
    write_json(TRAIN/'manifest.json', manifest)
    print(f'具备 {len(entries)} 个带噪训练条件，仍缺 {missing}', flush=True)


def bundle(archive, extra):
    source = [ROOT / 'research' / folder / filename
              for folder, files in SOURCES.items() for filename in files]
    for name in extra:
        p = (HERE.parent / name).resolve()
        if not (p.is_relative_to(HERE.parent) and p.suffix == '.py'):
            raise ValueError(name)
        source.append(p)
    paths = source + [TRAIN/'manifest.json', *(TRAIN/k for k in package()['files'])]
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
        for path in paths:
            z.write(path, path.relative_to(ROOT))
    print('合法包', archive, archive.stat().st_size, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--partial', action='store_true', help='允许尚未采集完的高对比子集')
    p.add_argument('--extra', nargs='*', default=['transfer.py'])
    p.add_argument('--tag', default='legal')
    args = p.parse_args()
    prepare(args.partial)
    bundle(OUT/(args.tag+'.zip'), args.extra)
