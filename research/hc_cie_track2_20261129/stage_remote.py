"""Stage only frozen synthetic inverse inputs for the paired XINAN basin cohort."""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from inputs_model import AUSTRIA, HERE, R13, ROOT, R13_ROOT, _path


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    files = [_path(case_id) for case_id in AUSTRIA + R13]
    files.append(R13_ROOT / "data_public/fresh48/MANIFEST.json")
    files.extend(HERE / name for name in ("solver.py", "run_study.py", "inputs_model.py", "material_step.py", "FROZEN_ZH.md"))
    files.extend(p for p in (HERE / "inputs/reference").rglob("*.py"))
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as out:
        for source in files:
            out.write(source, source.relative_to(ROOT).as_posix())
        out.writestr((HERE / "results").relative_to(ROOT).as_posix() + "/", "")
    print(args.output, args.output.stat().st_size)


if __name__ == "__main__":
    main()
