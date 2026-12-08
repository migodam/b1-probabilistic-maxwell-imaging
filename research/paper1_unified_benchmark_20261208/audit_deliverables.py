"""Check completeness and re-score the arrays behind the published tables."""

from pathlib import Path
import csv
import json
import re
import subprocess

import numpy as np
from PIL import Image

from reference_inventory import HERE, OUT, ROOT, SIGMA, archive_dict, rms


FIGURES = ("fig1_calibration", "fig2_physical_model", "fig3_backends", "fig4_engineering")
BANNED = r"\b(?:fixture|certif(?:ied|icate)|gate|witness|arm|cohort|contract|graft|TEWB\d+|pmwb3d_\w+)\b"


def read_json(path):
    return json.loads(path.read_text())


def verify_vector():
    design = read_json(OUT/"predictions/design.json")
    compared = set()
    max_difference = 0.
    counts = {"fitted":0, "scored":0, "mesh_eligible":0, "own_model_scores":0}
    for job in design["jobs"]:
        key = "__".join(job)
        if key in compared:
            raise ValueError(f"Repeated experimental comparison: {key}")
        compared.add(key)
        meta = read_json(OUT/"predictions"/f"{key}.json")
        row = read_json(OUT/"scores"/f"{key}.json")
        if [meta[k] for k in ("mother", "regime", "calibration", "model", "method")] != job:
            raise ValueError(f"Missing matched fit for {key}")
        if "metrics" not in row:
            if meta["status"] != "no candidate":
                raise ValueError(f"Candidate was withheld from independent scoring: {key}")
            continue
        counts["fitted"] += 1
        arrays = archive_dict(OUT/"scores"/f"{key}.npz")
        material = archive_dict(OUT/"predictions"/f"{key}.npz")["material"]
        if not (np.isfinite(material).all() and meta["paid_candidate_s"] <= design["wall_budget_s"]):
            raise ValueError(f"Invalid selected fit {key}")
        counts["scored"] += 1
        counts["mesh_eligible"] += int(row["refined_reference"])
        counts["own_model_scores"] += int("H1_native" in row["metrics"] and "H2_native" in row["metrics"])
        n0, n1 = row["scoring_grids"]
        for block in ("H1", "H2"):
            for mode in ("predicted", "native"):
                name = f"{block}_{mode}_n{n1}"
                if name not in arrays:
                    if mode == "predicted" or meta["model"] != "full":
                        raise ValueError(f"Missing {mode} complex waves for {key} {block}")
                    continue
                stats = row["metrics"][block if mode == "predicted" else f"{block}_native"]
                shape = arrays[f"{block}_observed"].shape
                if shape != arrays[name].shape or arrays[name].size != stats["count"]:
                    raise ValueError(f"Independent mask mismatch for {key} {block}")
                actual = rms(arrays[name]-arrays[f"{block}_observed"])/SIGMA
                refinement = rms(arrays[name]-arrays[f"{block}_{mode}_n{n0}"])/SIGMA
                difference = max(abs(actual-stats["sigma"]), abs(refinement-stats["refinement_sigma"]))
                max_difference = max(max_difference, difference)
    if max_difference > 2e-10:
        raise ArithmeticError(f"Stored complex wave scores disagree by {max_difference}")
    return {"planned":len(compared), "maximum_score_difference_sigma":max_difference, **counts}


def verify_rf():
    audit = list((OUT/"rf/audits").glob("*__R[123].json"))
    reports = [read_json(path) for path in audit]
    if len(reports) != 36 or len({(r["case"], r["regime"]) for r in reports}) != 36:
        raise ValueError("RF matrix needs 12 mothers by three regimes")
    if any(len(r["methods"]) != 12 for r in reports):
        raise ValueError("One or more RF comparisons has not been run")
    for r in reports:
        key = f"{r['case']}__{r['regime']}.npz"
        if not all((OUT/"rf"/stage/key).is_file() for stage in ("legal", "sealed")):
            raise FileNotFoundError(f"Missing legal or reference waves for {key}")
    with (OUT/"rf/mechanisms.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1296:
        raise ValueError("RF mechanism table is missing method-frequency rows")
    with (OUT/"rf_tm/mechanisms.csv").open(newline="") as stream:
        tm_rows = list(csv.DictReader(stream))
    if (len({(r["case"], r["regime"], r["method"]) for r in tm_rows}) != 324
            or len(tm_rows) != 324 or {float(r["frequency"]) for r in tm_rows} != {350e6}):
        raise ValueError("TM calibration needs nine mothers, three regimes, and twelve methods at 350 MHz")
    for case, regime in {(r["case"], r["regime"]) for r in tm_rows}:
        if any(not (OUT/"rf_tm"/stage/f"{case}__{regime}.npz").is_file() for stage in ("legal", "sealed")):
            raise FileNotFoundError(f"Missing measured or reference TM waves for {case}, {regime}")
    return {"observations":len(reports), "methods":12, "frequency_rows":len(rows), "tm_rows":len(tm_rows),
            "worst_replayed_reference_gap_base_sigma":max(float(r["reference_grid_worst_group_base_sigma"]) for r in rows)}


def verify_tm(rows):
    scored = 0
    maximum = 0.
    for row in rows:
        if row["status"] != "scored":
            continue
        scored += 1
        arrays = archive_dict(ROOT/row["score_arrays"])
        if not (ROOT/row["candidate"]).is_file():
            raise FileNotFoundError(f"TM fit missing for {row['mother']}")
        held = np.ix_(arrays["h1_receivers"], arrays["h1_receivers"])
        predictions = (
            ("h1", "h1_sigma", arrays["fit_common_physics_raw_target"][held]),
            ("h1", "h1_native_sigma", arrays["fit_predicted_raw_target"][held]),
            ("h2", "h2_sigma", arrays["holdout_common_physics_raw_target"]),
            ("h2", "h2_native_sigma", arrays["holdout_predicted_raw_target"]),
        )
        for block, field, wave in predictions:
            observed = arrays[f"{block}_observed"]
            scale = float(arrays[f"{block}_noise_rms"])
            if observed.shape != wave.shape or not np.isfinite(wave).all() or not scale > 0:
                raise ValueError(f"Invalid TM independent {block} wave for {row['mother']}")
            maximum = max(maximum, abs(rms(wave-observed)/scale-float(row[field])))
    if maximum > 2e-10:
        raise ArithmeticError(f"Stored TM scores disagree by {maximum} sigma")
    return {"planned":len(rows), "scored":scored, "maximum_score_difference_sigma":maximum}


def verify_figures():
    data = []
    for key in FIGURES:
        pdf = HERE/"figures"/f"{key}.pdf"
        png = pdf.with_suffix(".png")
        content = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
        if re.search(BANNED, content, re.I):
            raise ValueError(f"Internal wording in {pdf.name}")
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
        box = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
        if not box:
            raise ValueError(f"Missing PDF dimensions in {pdf.name}")
        width, height = np.asarray(box.groups(), dtype=float)/72
        with Image.open(png) as pic:
            size = pic.size
            dpi = pic.info.get("dpi", (0, 0))
        if abs(width - 7.16) > .003 or abs(size[0]-4296)>1 or any(abs(d - 600) > .03 for d in dpi):
            raise ValueError(f"Incorrect IEEE width or raster resolution in {key}")
        fonts = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True, check=True).stdout
        if not fonts or not all(re.search(r"\byes\s+yes\s+yes\s+\d+\s+\d+\s*$", ln) for ln in fonts.splitlines()[2:]):
            raise ValueError(f"A font is missing embedded Unicode glyphs in {key}")
        data.append(dict(file=pdf.name, width_in=float(width), height_in=float(height), png_px=size, dpi=dpi))
    return data


def main():
    csv_path = HERE/"tables/UNIFIED_MAIN_TABLE.csv"
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    vector = verify_vector()
    tm = [r for r in rows if r["physics"] == "TM"]
    if len(rows) != vector["planned"]+72 or len(tm) != 72:
        raise ValueError("Main table fails the full TE, 3D and TM experiment count")
    for filename in ("index.html", "handoff.html", "results.html", "tables/UNIFIED_MAIN_TABLE.tex"):
        if not (HERE/filename).is_file():
            raise FileNotFoundError(HERE/filename)
    export = {"vector":vector, "tm":verify_tm(tm), "tm_rows":len(tm), "rf":verify_rf(), "figures":verify_figures()}
    (OUT/"deliverable_checks.json").write_text(json.dumps(export, indent=2)+"\n")
    print(json.dumps(export, indent=2))


if __name__ == "__main__":
    main()
