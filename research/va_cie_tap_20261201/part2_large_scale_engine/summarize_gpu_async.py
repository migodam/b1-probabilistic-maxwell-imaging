"""Compare CUDA worker schedules with the same work and original-wave qualification."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from gpu_async_ablation import MODES
from summarize_gpu_batch import step_work
from summarize_solver import format_value
from verify_part2 import test_qualification


def plot_schedule(raw, output):
    trials = [next(row for row in raw["trials"] if row["mode"] == mode and row["repeat"] == 0)
              for mode in raw["contract"]["modes"]]
    names = dict(serial="One lane", parallel_2="Two lanes, no gate",
                 staggered_2="Two lanes, staggered", staggered_4="Four lanes, staggered")
    colors = ("#78909c", "#eab35c", "#527db3", "#176952")
    labels = ("Prepare on host", "Wait to submit", "Set up operator", "Solve and check")
    fig, axes = plt.subplots(len(trials), 1, figsize=(8.1, 2.1*len(trials)), sharex=True, squeeze=False)
    for ax, trial in zip(axes[:, 0], trials, strict=True):
        for lane, row in enumerate(trial["work"]):
            marks = [row[k] for k in ("started_seconds", "prepared_seconds", "submitted_seconds",
                                     "first_solve_seconds", "finished_seconds")]
            for begin, end, color in zip(marks, marks[1:], colors):
                if begin is not None and end is not None:
                    ax.barh(lane, end-begin, left=begin, color=color, height=.55)
        ax.set_yticks(range(len(trial["work"])), [r["job"].removeprefix("part2_main_").removesuffix("__8l")
                                                for r in trial["work"]], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(names[trial["mode"]], loc="left", fontsize=10, weight="bold")
        ax.axvline(trial["wall_seconds"], ls=":", color="#20323d", lw=.9)
        ax.grid(axis="x", alpha=.25)
        samples = trial["telemetry"]["utilization"]
        if samples:
            gpu = ax.twinx()
            gpu.plot([r["seconds"] for r in samples], [r["gpu_percent"] for r in samples],
                     color="#8c4b79", alpha=.72, lw=1.)
            gpu.set_ylim(0, 100)
            gpu.set_yticks((0, 50, 100))
            gpu.set_ylabel("GPU %", fontsize=8, color="#8c4b79")
            gpu.tick_params(axis="y", labelsize=7, colors="#8c4b79")
    axes[-1, 0].set_xlabel("Elapsed seconds")
    fig.legend(handles=[Patch(facecolor=c, label=n) for c, n in zip(colors, labels, strict=True)],
               loc="upper center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .94))
    for ext in ("png", "pdf"):
        fig.savefig(output/f"ASYNC_SCHEDULE.{ext}", dpi=220)
    plt.close(fig)


def trial_data(trial, contract, path, reference):
    assert sorted(row["job"] for row in trial["work"]) == sorted(map(str, contract["jobs"]))
    assert trial["qualified"] == sum(row["qualified"] for row in trial["work"])
    assert (trial["workers"], trial["staggered"]) == MODES[trial["mode"]]
    assert 0 <= trial["active_jobs_peak"] <= trial["workers"]
    if contract["device"] == "cuda" and trial["workers"] > 1:
        streams = {row["stream"] for row in trial["work"] if row["stream"] is not None}
        assert len(streams) <= trial["workers"]
    if trial["staggered"]:
        initial = trial["work"][:trial["workers"]]
        for left, right in zip(initial, initial[1:]):
            if left["first_solve_seconds"] is not None and right["submitted_seconds"] is not None:
                assert left["first_solve_seconds"] <= right["submitted_seconds"]
    work = Counter()
    residuals, widths = [], []
    for row in trial["work"]:
        if contract["kind"] == "fixed":
            if "setup" not in row:
                continue
            assert row["setup"]["counts"]["LU"] == 1
            work["lu"] += 1
            for direction in ("forward", "adjoint"):
                solve = row[direction]
                test_qualification({"solve": solve})
                counts = solve["cost"]["counts"]
                assert counts["final_original_residual_RHS"] == row["observation"]["tx_count"]
                widths.append(solve["cost"]["rhs_chunk"])
                work["fft_total"] += counts["Green_FFT_2D_transforms"]+counts["Green_IFFT_2D_transforms"]
                if solve["max_relative_residual"] is not None:
                    residuals.append(solve["max_relative_residual"])
        else:
            for event in row.get("events", []):
                test_qualification(event)
                val = event.get("solve", {}).get("max_relative_residual")
                if val is not None:
                    residuals.append(val)
            data = step_work(row)
            work.update({key: data[key] for key in ("lu", "fft_total")})
            if data["batch_min"] is not None:
                widths.extend((data["batch_min"], data["batch_max"]))

    diff = []
    with np.load(path/trial["arrays"], allow_pickle=False) as arrays:
        for key in arrays:
            values = arrays[key]
            assert np.isfinite(values).all()
            if key in reference:
                expected = reference[key]
                diff.append(float(np.linalg.norm(values-expected)/max(np.linalg.norm(expected), 1e-300)))
        same_outputs = sorted(reference) == sorted(arrays)
    memory = trial["telemetry"]["memory"]
    gpu = [r["gpu_percent"] for r in trial["telemetry"]["utilization"]]
    return dict(mode=trial["mode"], workers=trial["workers"], repeat=trial["repeat"], qualified=trial["qualified"],
                wall_seconds=trial["wall_seconds"], active_peak=trial["active_jobs_peak"],
                active_average=trial["active_jobs_average"], jobs_per_minute=60*len(contract["jobs"])/trial["wall_seconds"],
                gpu_median=median(gpu) if gpu else None, gpu_mean=mean(gpu) if gpu else None, gpu_samples=len(gpu),
                memory_peak_mib=memory["device_global_sampled_peak_bytes"]/2**20 if memory else None,
                min_source_batch=min(widths, default=None), max_source_batch=max(widths, default=None),
                original_residual_max=max(residuals, default=None), lu=work["lu"], fft_total=work["fft_total"],
                same_outputs=same_outputs, max_relative_output_difference=max(diff, default=None))


def summarize(source, output):
    raw = json.loads(source.read_text(encoding="utf-8"))
    contract = raw["contract"]
    if contract["device"] == "cuda":
        assert "RTX 4060" in raw["hardware"]["gpu"] and contract["exclusive"]
    arms = {(r["mode"], r["repeat"]): r for r in raw["trials"]}
    assert len(arms) == len(raw["trials"])
    modes = contract["modes"]
    assert set(arms) == set(product(modes, range(contract["repeats"])))
    baseline = "serial" if "serial" in modes else modes[0]
    trials = []
    for rep in range(contract["repeats"]):
        with np.load(source.parent/arms[baseline, rep]["arrays"], allow_pickle=False) as archive:
            reference = dict(archive)
        for mode in modes:
            trials.append(trial_data(arms[mode, rep], contract, source.parent, reference))

    qualification = "接受更新" if contract["kind"] == "dbim" else "合格"
    lines = ["# 独立任务流并行配对", "",
             "每臂执行同一组任务和工作区上限。表内耗时从任务提交到原全波审计及结果搬回。"
             "GPU 利用率按同一采样程序的试次中位数再汇总。峰值活动路数由各任务的实测起止时间核对。", "",
             f"|调度|峰值活动路数|平均活动路数|{qualification}／总任务|墙秒|件／分|配对吞吐比|GPU 利用率中位 %|峰显存 MiB|FFT 次数|LU 次数|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    labels = dict(serial="一路", parallel_2="两路同时起步", staggered_2="两路错开", staggered_4="四路错开")
    groups = {}
    for mode in modes:
        group = [r for r in trials if r["mode"] == mode]
        fields = ("active_average", "wall_seconds", "jobs_per_minute", "gpu_median", "gpu_mean",
                  "memory_peak_mib", "lu", "fft_total")
        row = {k: median(vals) if (vals := [r[k] for r in group if r[k] is not None]) else None for k in fields}
        row.update(qualified=sum(r["qualified"] for r in group), total=len(contract["jobs"])*len(group),
                   active_peak=max(r["active_peak"] for r in group),
                   original_residual_max=max((r["original_residual_max"] for r in group
                                              if r["original_residual_max"] is not None), default=None),
                   median_paired_speedup=median(arms[baseline, r["repeat"]]["wall_seconds"]/r["wall_seconds"]
                                                for r in group),
                   same_outputs=all(r["same_outputs"] for r in group),
                   max_relative_output_difference=max((r["max_relative_output_difference"] for r in group
                                                       if r["max_relative_output_difference"] is not None), default=None))
        groups[mode] = row
        counts = f"{row['qualified']}/{row['total']}"
        keys = ("wall_seconds", "jobs_per_minute", "median_paired_speedup", "gpu_median", "memory_peak_mib",
                "fft_total", "lu")
        lines.append(f"|{labels[mode]}|{row['active_peak']}|{row['active_average']:.2f}|{counts}|"
                     +"|".join(format_value(row[k], 2) for k in keys)+"|")
    output.mkdir(parents=True, exist_ok=True)
    (output/"ASYNC_TIMING_ZH.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    (output/"ASYNC_SUMMARY.json").write_text(json.dumps(dict(contract=contract, groups=groups, trials=trials),
                                                     indent=2)+"\n", encoding="utf-8")
    plot_schedule(raw, output)
    print("ASYNC VERIFIED", contract["kind"], len(trials), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.input, args.out)
