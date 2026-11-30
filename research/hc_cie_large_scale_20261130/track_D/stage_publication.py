"""Stage the reports, public research bundle and safe inherited solver source."""
from __future__ import annotations

import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
TRACK4 = WORKSPACE/".artifacts/hc_cie_parallel_20261129/track4_array_wavefront"
CAMPAIGN = WORKSPACE/".artifacts/hc_cie_tap_campaign_20261130"
SRAP = WORKSPACE/"research/srap_cie_array_study_20261121"
PUBLIC = "research/hc_cie_large_scale_20261130/track_D"
S1 = "sub1_unified_operator"
S2 = "sub2_interleaved_hardware"
FRESNEL = f"{S2}/fresnel"
SYNTH = f"{S2}/synthetic"
VECTOR = f"{S2}/vector"


def site_files():
    include = set()
    roots = (".", S1, f"{S1}/results", S2, FRESNEL, SYNTH, VECTOR,
             f"{FRESNEL}/long30", f"{FRESNEL}/vendor", "registry")
    for folder in roots:
        for pattern in ("*.md", "*.py", "*.csv", "*.json"):
            include.update(p for p in (HERE/folder).glob(pattern) if p.is_file())
    for folder in (S1, f"{S1}/results", FRESNEL, f"{FRESNEL}/long30", SYNTH, VECTOR):
        for pattern in ("*.png", "*.pdf", "*_cost.json"):
            include.update((HERE/folder/"figures").glob(pattern))
    for rel in ("ORIGINAL_REQUEST.txt", f"{S1}/qualification/PROXIMAL_CUDA.json",
                f"{S1}/qualification/PROXIMAL_CPU.json", f"{S1}/qualification/PROJECTION_CHECK.json",
                f"{S1}/predictions_cuda/RUN_RECEIPT.json", f"{S1}/results/heldout_predictions/INDEX.csv",
                f"{SYNTH}/run/GEOMETRY.json", f"{SYNTH}/run/MANIFEST.json", f"{SYNTH}/run/PAIRED.json",
                f"{SYNTH}/run/METRICS.csv", f"{SYNTH}/run/GEOMETRY_TO_IMAGES.json", f"{SYNTH}/scratch-removed.jsonl",
                f"{VECTOR}/geometry/summary.json", f"{VECTOR}/acquisition/cost.json",
                f"{VECTOR}/evaluation/objects.csv", f"{VECTOR}/evaluation/paired_objects.csv",
                f"{VECTOR}/evaluation/paired_summary.json", f"{VECTOR}/evaluation/scoring_cost.json",
                f"{VECTOR}/online/cost.json", f"{VECTOR}/online/cuda_startup.json", f"{VECTOR}/online/cohort_seal.json",
                f"{VECTOR}/d2_vector_cuda.log", f"{VECTOR}/cuda_transport.log",
                f"{VECTOR}/cpu_fit_smoke.log", f"{VECTOR}/cpu_fit_smoke_attempt1.log"):
        if (HERE/rel).is_file():
            include.add(HERE/rel)
    include.discard(HERE/S1/"pull_d1.py")
    return include


def linked_assets(target, include):
    for f in include:
        path = target/f.relative_to(HERE)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f,path)


def archive_sources():
    sources = set()
    for f in ("synthetic/physics.py", "synthetic/baselines.py", "synthetic/run_inversion.py", "synthetic/layouts.py",
              "synthetic/score.py", "fresnel/masked_soft_visible.py", "vector/online.py", "vector/common.py",
              "vector/FREEZE.json", "vector/acquisition/reference.json",
              "references/HC_CIE_research_20261129/experiment/one_mechanism.py",
              "references/HC_CIE_research_20261129/route_b/reciprocity.py"):
        sources.add((TRACK4/f, TRACK4/f))
    for f in ("campaign_inputs.py", "gpu_solver.py", "physics_avl_cie.py", "repair_dr.py", "repair_physics.py",
              "cuda_loop.py", "cpu_reference.py", "fine_solve.py", "synthetic_forward.py", "eval_all_benchmarks.py",
              "benchmark_statistics.py", "cost_ledger.py", "all_results.csv"):
        sources.add((CAMPAIGN/f, CAMPAIGN/f))
    for rel in ("legacy_la.py", "data2d.py", "vector/physics.py"):
        path = SRAP/rel
        if path.is_file():
            sources.add((path, path))
    srap_ref = SRAP/"vendor_repo/research"
    if not srap_ref.is_dir():
        # The historical SRAP runner can instead use the delegated reference worktree.
        sys.path.insert(0, str(SRAP))
        import legacy_la
        srap_ref = legacy_la.REPO_ROOT/"research"
    for name in ("research_max_struct_r2", "research_max_struct_r4", "research_max_struct_r6", "research_max_struct_r8",
                 "research_fbg_r3_experiments", "research_z_alg_r4_diversity"):
        for path in (srap_ref/name/"src").glob("*.py"):
            sources.add((path, SRAP/"vendor_repo/research"/name/"src"/path.name))
    with (HERE/S1/"OBSERVATION_LEDGER.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            old = CAMPAIGN/row["old_prediction"]
            if old.is_file():
                sources.add((old, old))
    return sources


def archive_results():
    """Include new synthetic truth separately and archive derived outputs with no lab receive values."""
    paths = set()
    patterns = (
        f"{S1}/predictions_cuda/*.npz", f"{S1}/predictions_cuda/*.json", f"{S1}/results/heldout_predictions/*.npz",
        f"{FRESNEL}/runs/*.npz", f"{FRESNEL}/predictions/*.npz",
        f"{FRESNEL}/long30/runs/*.npz", f"{FRESNEL}/long30/predictions/*.npz",
        f"{VECTOR}/evaluation/*.csv", f"{VECTOR}/evaluation/*.json", f"{VECTOR}/predictions/*.npz", f"{VECTOR}/predictions/*.json",
        f"{VECTOR}/geometry/*.npz", f"{VECTOR}/acquisition/private/*.npz", f"{VECTOR}/acquisition/online/*.npz",
        f"{VECTOR}/online/*.npz", f"{VECTOR}/online/*.json", f"{VECTOR}/evaluation/*.npz",
        f"{SYNTH}/run/offline/*.npz", f"{SYNTH}/run/SCORING_COSTS.json",
        f"{SYNTH}/run/COMPLETION_*.json", f"{SYNTH}/run/generation/*.json",
    )
    for p in patterns:
        paths.update(HERE.glob(p))
    return paths


def write_scalar_predictions(bundle):
    for parent in (HERE/SYNTH/"run").glob("predictions_*"):
        for path in sorted(parent.glob("*/*.npz")):
            with BytesIO() as out, np.load(path, allow_pickle=False) as saved:
                np.savez_compressed(out, material=saved["material"])
                bundle.writestr(path.relative_to(WORKSPACE).as_posix(), out.getvalue())
            receipt = path.with_suffix(".json")
            bundle.write(receipt, receipt.relative_to(WORKSPACE).as_posix())


def write_d1_synthetic_inputs(bundle):
    original = CAMPAIGN/"supplement_online"
    destination = CAMPAIGN/"supplement_online_synthetic"
    document = json.loads((original/"manifest.json").read_text())
    synthetic = {name:record for name,record in document["observations"].items() if not record["measured"]}
    sources = {record.get("stored_as",name) for name,record in synthetic.items()}
    operators = {record["operator_id"] for record in synthetic.values()}
    document.update(ids=[k for k in document["ids"] if k in synthetic], observations=synthetic,
                    operators={k:v for k,v in document["operators"].items() if k in operators})
    bundle.writestr((destination/"manifest.json").relative_to(WORKSPACE).as_posix(),json.dumps(document,ensure_ascii=False))
    for folder, keys in (("operators",operators),("observations",sources)):
        for key in sorted(keys):
            rel = f"{folder}/{key}.npz"
            bundle.write(original/rel, (destination/rel).relative_to(WORKSPACE).as_posix())


def make_zip(dest, include):
    compact = HERE/"dispatch/synthetic_public_compact.npz"
    with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=5) as bundle:
        for path in sorted(include | archive_results()):
            bundle.write(path, path.relative_to(WORKSPACE).as_posix())
        for source, path in sorted(archive_sources()):
            bundle.write(source, path.relative_to(WORKSPACE).as_posix())
        for rel in (f"{S1}/run_xinan.cmd", f"{SYNTH}/windows_cpu.cmd"):
            bundle.write(HERE/rel, (HERE/rel).relative_to(WORKSPACE).as_posix())
        bundle.write(compact, compact.name)
        write_scalar_predictions(bundle)
        write_d1_synthetic_inputs(bundle)
        bundle.writestr("TRACK_D_BUNDLE.md", "# Track D 公开复现包\n\n从已有 B1 工程根解包，按 "
                        ".artifacts/hc_cie_large_scale_20261130/track_D/REPRODUCE_ZH.md 运行。\n"
                        "合成盲输入和事后评分真值分开放置。Fresnel 原读数请从原实验作者的链接取得。\n")


def link_from_research_index(worktree):
    page = worktree/"research/index.html"
    marker = "<!-- HC_CIE_TRACK_D_20261130 -->"
    before = page.read_text()
    if marker in before:
        return
    close = before.rfind("</main>")
    if close < 0:
        raise ValueError("Research index has no main section")
    rel = Path(PUBLIC).relative_to("research").as_posix()
    entry = (marker+'<section class="card"><h2>HC-CIE Track D · 连续算子与暗室布阵</h2>'
             '<p>连续剂量三臂消融、Fresnel 四反演器双留出及矢量 DDA 半球和柱面配对。</p>'
             f'<p><a href="{rel}/">研究报告</a> · <a href="{rel}/reproduce.html">代码与复现</a></p></section>\n')
    page.write_text(before[:close]+entry+before[close:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worktree", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    target = args.worktree/PUBLIC
    entries = site_files()
    linked_assets(target, entries)
    subprocess.run([sys.executable, str(HERE/"render_site.py"), "--root", str(target)], check=True)
    make_zip(args.archive, entries)
    link_from_research_index(args.worktree)
    print(f"Staged {len(entries)} site files and {args.archive.stat().st_size} archive bytes")


if __name__ == "__main__":
    main()
