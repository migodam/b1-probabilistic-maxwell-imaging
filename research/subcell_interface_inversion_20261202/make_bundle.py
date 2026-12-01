"""Package code and the exact files needed to reproduce this study."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from study_data import OLD_CODE, OLD_RUN, ROOT, RUN, THIS


PRIOR_CODE = ('acquire.py', 'analytic_audit.py', 'coarse.py', 'fine.py', 'fine_tangent.py', 'inverse.py',
              'materials.py', 'preflight.py', 'subcell.py', 'te_fvm.py', 'te_operator.py', 'FREEZE.md')
PRIOR_DATA = ('obs', 'offline', 'preflight', 'fields', 'acquisition', 'subcell')
SKIP = {'__pycache__', '.DS_Store'}


def files_below(folder):
    return [p for p in folder.rglob('*') if p.is_file() and not (SKIP & set(p.parts))
            and not p.name.endswith(('.partial', '.tmp.npz', '.pyc'))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sources = files_below(THIS)
    sources.extend(OLD_CODE / code for code in PRIOR_CODE)
    for folder in PRIOR_DATA:
        sources.extend(files_below(OLD_RUN / folder))
    sources.extend((OLD_RUN / 'acquisition.json', OLD_RUN / 'subcell_matrix.csv'))
    sources.extend(files_below(RUN))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.out, 'w', compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for path in sorted(set(sources)):
            arcname = path.relative_to(ROOT)
            compression = ZIP_STORED if path.suffix in ('.npz', '.png', '.pdf') else ZIP_DEFLATED
            archive.write(path, arcname, compress_type=compression)
    print(f'Packaged {len(set(sources))} files to {args.out}', flush=True)


if __name__ == '__main__':
    main()
