"""Pack portable, frozen results and source into one release archive."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not (args.input / 'offline_scored.json').exists() or not (HERE / 'index.html').exists():
        parser.error('Finish offline evaluation and render the research report before packing')
    tmp = args.output.with_suffix('.partial.zip')
    with ZipFile(tmp, 'w', allowZip64=True, compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for root, prefix in ((HERE, 'study'), (args.input, 'run')):
            for file in sorted(root.rglob('*')):
                member = file.relative_to(root)
                if any(part.startswith('.') or part in ('__pycache__', 'neon-01') for part in member.parts):
                    continue
                if file.is_file():
                    method = ZIP_STORED if file.suffix in ('.png', '.npz') else ZIP_DEFLATED
                    archive.write(file, Path(prefix) / member, compress_type=method)
    tmp.replace(args.output)


if __name__ == '__main__':
    main()
