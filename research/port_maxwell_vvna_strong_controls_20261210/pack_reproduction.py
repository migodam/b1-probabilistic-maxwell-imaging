"""Bundle the exact consumed parent packets, scored endpoints, and replay code."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from campaign import ARCHIVE_ARMS, GEOMETRIES, HERE, OUT, PARENT_ART, PARENT_STUDY, ROOT, prior_window, schedule


def input_files():
    old_study = HERE.with_name("port_maxwell_parasitic_ceiling_break_20261209")
    vector = HERE.with_name("port_maxwell_vector_20261206")
    for filename in ("acquire.py", "design.py", "evaluate.py", "fit.py", "forward.py", "inverse.py", "network.py"):
        yield old_study / filename
    for filename in ("window.py", "geometry.py", "score_window.py", "render_site.py", "register.py"):
        yield PARENT_STUDY / filename
    for filename in ("pilot_open_pec.py", "pilot_vec_cavity.py"):
        yield vector / filename
    for geometry in GEOMETRIES:
        directory = PARENT_ART / geometry
        for filename in ("legal.npz", "sealed.npz", "contract.json", "scores/objects.csv"):
            yield directory / filename
        contract = prior_window.read_json(directory / "contract.json")
        for case in schedule(PARENT_ART, geometry):
            setting = contract["conditions"][case.condition]
            for method in ARCHIVE_ARMS.values():
                condition = setting[method] if method in ("static", "full") else case.condition
                yield prior_window.checkpoint(directory, condition, method, case.index)


def outputs():
    for suffix in (".py", ".md", ".txt", ".html", ".csv", ".json", ".pdf", ".png"):
        yield from HERE.rglob(f"*{suffix}")
    for folder in ("fits", "stage1", "timing"):
        yield from (OUT / folder).rglob("*.npz")
    for filename in ("predictions.npz", "endpoints_sealed.json"):
        yield OUT / filename
    yield from OUT.glob("*.log")


def bundle(output):
    sources = sorted(set(input_files()).union(outputs()))
    sources = [path for path in sources if ".tmp" not in path.name and "__pycache__" not in path.parts]
    temporary = output.with_suffix(".tmp.zip")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for path in sources:
            compress = ZIP_STORED if path.suffix in (".npz", ".png", ".pdf") else ZIP_DEFLATED
            archive.write(path, str(path.relative_to(ROOT)), compress_type=compress)
    temporary.replace(output)
    print(f"{output} · {len(sources)} files · {output.stat().st_size / 2**20:.1f} MiB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    bundle(parser.parse_args().output)


if __name__ == "__main__":
    main()
