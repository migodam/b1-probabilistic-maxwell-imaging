"""Offline five-frequency Gate 1 scores, maps, and paired verdict."""

import json

from gate1_multiband import ARMS, BLEND, CASES, HERE, OUTPUT, BUDGET, FREQ5, write_json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from design import AMPLITUDE, ImageBasis, make_waves

TITLES = ("DBIM + TV", "Soft-Visible CIE", "Two-stage DBIM", "VE, rank 1")
FORMAL_BASELINES = ("dbim_tv", "stage2_bg_dbim")


def map_to_fine(arm, raw, key):
    xy = arm["xy"]
    x, y = np.unique(xy[:, 0]), np.unique(xy[:, 1])
    fine_x, fine_y = raw["fine_x"], raw["fine_y"]
    interp = RegularGridInterpolator((y, x), arm[key][0].reshape(len(y), len(x)),
                                     bounds_error=False, fill_value=None)
    return interp(np.column_stack((np.clip(fine_y, y[0], y[-1]), np.clip(fine_x, x[0], x[-1]))))


def relative(pred, target):
    return float(np.linalg.norm(pred-target) / np.linalg.norm(target))


def weighted_rms(errors, weights):
    return float(np.sqrt(np.average(abs(errors)**2, weights=weights)))


def score(arm, raw, positive):
    recon = map_to_fine(arm, raw, "fit_chi")
    host = map_to_fine(arm, raw, "host")
    target = raw["true_chi"]
    xy = np.column_stack((raw["fine_x"], raw["fine_y"]))
    weak, strong = raw["weak_weight"], raw["host_weight"]
    weak_amp = float(np.max((raw["positive_chi"][0]-raw["host_chi"][0]).real))
    cavity = np.hypot(xy[:, 0] + .014, xy[:, 1] - .002) <= .058
    actual = weak >= .5
    found = cavity & (recon.real >= weak_amp*.5)
    weak_mean = float(np.average(recon.real, weights=weak))
    weak_abs_mean = float(np.average(abs(recon), weights=weak))
    weak_incr_mean = float(np.average((recon-host).real, weights=weak))
    mask = map_to_fine({"xy": arm["xy"], "support": raw["blind_host_weight"][None, :]},
                       raw, "support")
    bg = 1 - strong - weak if positive else 1 - strong
    out = {
        "full_real_l2_rel": relative(recon.real, target.real),
        "full_complex_l2_rel": relative(recon, target),
        "host_interior_complex_rms": weighted_rms(recon-target, strong),
        "weak_position_complex_rms": weighted_rms(recon-target, weak),
        "background_complex_rms": weighted_rms(recon-target, bg),
        "weak_position_coarse_real_mean": weak_mean,
        "weak_position_coarse_abs_mean": weak_abs_mean,
        "weak_position_inferred_increment_real_mean": weak_incr_mean,
        "weak_position_fixed_host_real_mean": float(np.average(host.real, weights=weak)),
        "weak_position_frozen_host_fraction": float(np.average(mask, weights=weak)),
        "weak_true_amplitude": weak_amp,
        "weak_relative_amplitude_error": abs(weak_mean-weak_amp)/weak_amp if positive else None,
        "weak_negative_ratio": weak_abs_mean/weak_amp if not positive else None,
        "weak_negative_real_ratio": float(np.average(abs(recon.real), weights=weak))/weak_amp
        if not positive else None,
        "weak_cavity_iou": float(np.sum(found & actual)/np.sum(found | actual)) if positive else None,
        "weak_cavity_centroid_error_mm": None,
        "cavity_over_half_target_fraction": float(np.sum(found)/np.sum(cavity)),
    }
    if positive and found.any():
        actual_center = np.average(xy, weights=weak, axis=0)
        centroid = np.average(xy[found], weights=recon.real[found], axis=0)
        out["weak_cavity_centroid_error_mm"] = float(1000*np.linalg.norm(centroid-actual_center))
    data, clean = raw["Y"], raw["positive_port"] if positive else raw["host_port"]
    prediction = arm["all_ports"]
    divisions = {
        "train": (raw["train_rx"], raw["train_tx"]),
        "held_source": (raw["train_rx"], raw["held_tx"]),
        "held_receiver": (raw["held_rx"], raw["train_tx"]),
        "double_holdout": (raw["held_rx"], raw["held_tx"]),
    }
    for key, (rx, tx) in divisions.items():
        subset = np.ix_(np.arange(len(data)), rx, tx)
        pred, observed, truth = prediction[subset], data[subset], clean[subset]
        out[key] = {"clean_rel": relative(pred, truth), "observed_rel": relative(pred, observed),
                    "clean_per_band_rel": [relative(a, b) for a, b in zip(pred, truth, strict=True)]}
    return out, recon


def draw_maps(name, raw, results, limit, title, suffix):
    gx, gy = np.unique(raw["fine_x"]), np.unique(raw["fine_y"])
    shape = (len(gy), len(gx))
    extent = [gx[0], gx[-1], gy[0], gy[-1]]
    arm_names = ARMS + ((BLEND,) if BLEND in results else ())
    titles = TITLES + (("Blended VE",) if BLEND in results else ())
    fig, axs = plt.subplots(2, len(arm_names)+1, figsize=(15, 6), layout="constrained")
    truth = raw["true_chi"].real
    contr = (truth, *(results[arm].real for arm in arm_names))
    for i, (ax, img, label) in enumerate(zip(axs[0], contr, ("Truth", *titles), strict=True)):
        im = ax.imshow(img.reshape(shape), origin="lower", extent=extent, vmin=0, vmax=limit,
                       cmap="magma", interpolation="nearest")
        ax.set_title(label)
        if suffix == "cavity":
            ax.set(xlim=(-.079,.051), ylim=(-.063,.067))
        if i > 0:
            ax.tick_params(labelleft=False)
    fig.colorbar(im, ax=axs[0], shrink=.7, label="Re contrast")
    max_err = 1.5 if suffix == "cavity" else 6.5
    for i, (ax, img) in enumerate(zip(axs[1], contr, strict=True)):
        im = ax.imshow((img-truth).reshape(shape), origin="lower", extent=extent, vmin=-max_err,
                       vmax=max_err, cmap="RdBu_r", interpolation="nearest")
        if suffix == "cavity":
            ax.set(xlim=(-.079,.051), ylim=(-.063,.067))
            ax.contour(gx, gy, raw["weak_weight"].reshape(shape), levels=[.5], colors="black",
                       linewidths=.6)
        if i > 0:
            ax.tick_params(labelleft=False)
    fig.colorbar(im, ax=axs[1], shrink=.7, label="Signed error")
    axs[0, 0].set_ylabel("y (m)")
    axs[1, 0].set_ylabel("y (m)")
    for ax in axs[1]:
        ax.set_xlabel("x (m)")
    fig.suptitle(title)
    fig.savefig(OUTPUT / f"{name}__{suffix}.png", dpi=150)
    plt.close(fig)


def decide(metrics, key, baselines=FORMAL_BASELINES):
    pos, neg = (metrics[n] for n in CASES)
    test = pos[key]
    return {
        "weak_amplitude_error_below_each_baseline": all(
            test["weak_relative_amplitude_error"] < pos[arm]["weak_relative_amplitude_error"]
            for arm in baselines
        ),
        "weak_cavity_iou_above_each_baseline": all(
            test["weak_cavity_iou"] > pos[arm]["weak_cavity_iou"] for arm in baselines
        ),
        "negative_position_below_25pct": neg[key]["weak_negative_ratio"] < .25,
        "host_interior_nondegrade_vs_each_baseline": all(
            group[key]["host_interior_complex_rms"] <= group[arm]["host_interior_complex_rms"]
            for group in (pos, neg) for arm in baselines
        ),
        "held_ports_nondegrade_vs_each_baseline": all(
            group[key][split]["clean_rel"] <= group[arm][split]["clean_rel"]
            for group in (pos, neg) for arm in baselines
            for split in ("held_source", "held_receiver", "double_holdout")
        ),
    }


def check_unreduced(arm, full_waves):
    basis = ImageBasis(full_waves[0])
    np.testing.assert_array_equal(arm["xy"], full_waves[0].xy[basis.ids])
    pred = []
    for wave, material in zip(full_waves, arm["fit_chi"], strict=True):
        q = np.zeros(wave.n, complex)
        q[basis.ids] = material
        pred.append(AMPLITUDE * wave.solve(q)[0])
    err = relative(np.array(pred), arm["all_ports"])
    if err > 2e-10:
        raise AssertionError(f"Exact exterior Schur reduction discrepancy {err}")
    return err


def write_report(metrics, arms, payload):
    pos, neg = (metrics[n] for n in CASES)
    decision = "不晋级" if payload["gate_verdict"] == "NO_GO_CASE" else "本配对通过"
    desc = [
        "# 五频闭壳 Gate 1",
        "",
        f"**{decision}**。无损闭壳阳性和精确删核阴性来自同一件已曝光二维标量 TM 合成材料。"
        "每臂使用相同五频 10% 训练端口和 30 秒总墙钟合同。",
        "",
        "统一以全部原始训练复端口相对误差选择截止前完成原物理审计的最优材料。"
        "表中三类留出是训练接收×留出源、留出接收×训练源、留出接收×留出源，"
        "分别和细网格干净端口比较。阶段二臂包括封存宿主的实付 Stage 1，VE 另计波束设计。"
        "两阶段臂冻结相同宿主，同时只在同一盲补集添加被动材料。",
        "",
        "## 阳性",
        "",
        "| 方法 | 弱区均值 | 幅度相对误差 | 腔内 IoU | 质心误差 mm | 宿主 RMS | 背景 RMS | 训练相对误差¹ | 留源 | 留收 | 双留出 | 实付 s | 原频审计数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = dict(zip(ARMS, TITLES, strict=True)) | {BLEND: "Blended VE"}
    for arm in arms:
        m = pos[arm]
        center = m["weak_cavity_centroid_error_mm"]
        c = f"{center:.2f}" if center is not None else "—"
        desc.append(
            f'| {names[arm]} | {m["weak_position_coarse_real_mean"]:.3f} '
            f'| {m["weak_relative_amplitude_error"]:.3f} | {m["weak_cavity_iou"]:.3f} | {c} '
            f'| {m["host_interior_complex_rms"]:.3f} | {m["background_complex_rms"]:.3f} '
            f'| {m["train"]["observed_rel"]:.3f} | {m["held_source"]["clean_rel"]:.3f} '
            f'| {m["held_receiver"]["clean_rel"]:.3f} | {m["double_holdout"]["clean_rel"]:.3f} '
            f'| {m["charged_wall_s"]:.2f} | {m["original_audits"]} |'
        )
    desc += [
        "",
        "¹ 训练相对误差以带噪观测为分母。目标弱对比度为 0.85，腔内 IoU 和质心使用 0.425 的固定阈值。",
        "",
        "## 删核阴性",
        "",
        "| 方法 | 同位置绝对均值 | 同位置复幅度比 | 实部幅度比 | 宿主 RMS | 背景 RMS | 训练相对误差 | 留源 | 留收 | 双留出 | 实付 s | 原频审计数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        m = neg[arm]
        desc.append(
            f'| {names[arm]} | {m["weak_position_coarse_abs_mean"]:.3f} '
            f'| {m["weak_negative_ratio"]:.1%} | {m["weak_negative_real_ratio"]:.1%} '
            f'| {m["host_interior_complex_rms"]:.3f} '
            f'| {m["background_complex_rms"]:.3f} | {m["train"]["observed_rel"]:.3f} '
            f'| {m["held_source"]["clean_rel"]:.3f} | {m["held_receiver"]["clean_rel"]:.3f} '
            f'| {m["double_holdout"]["clean_rel"]:.3f} '
            f'| {m["charged_wall_s"]:.2f} | {m["original_audits"]} |'
        )
    labels = [
        "阳性弱区幅度误差优于两个 DBIM 对照",
        "阳性弱区腔内 IoU 优于两个 DBIM 对照",
        "阴性同位置幅度低于真阳性幅度的 25%",
        "阳阴性的强宿主内部复 RMS 均不退化",
        "阳阴性的每一类干净留出端口相对误差均不退化",
    ]
    desc += ["", "## 门控", ""]
    for label, result in zip(labels, payload["gate_tests"].values(), strict=True):
        desc.append(f"- {label}。{'通过' if result else '未通过'}。")
    amplitude_margin = (pos["stage2_bg_dbim"]["weak_relative_amplitude_error"]
                        - pos["ve_rank1"]["weak_relative_amplitude_error"])
    desc += ["", f"相对两阶段 DBIM，主 VE 的弱区幅度相对误差仅下降 {amplitude_margin:.2e}，两者都高估弱幅约 93%。"]
    if BLEND in arms:
        desc += ["", "Blended VE 为补充诊断。与主臂共享宿主、掩码、波束和 30 秒合同，"
                 "在完整端口与按 9 倍预期源数归一的投影端口 SSE 之间各分配一半权重。"]
        for label, result in zip(labels, payload["supplementary_blended_gate_tests"].values(), strict=True):
            desc.append(f"- {label}。{'通过' if result else '未通过'}。")
    emax = max(m["unreduced_forward_relative_error"] for rows in metrics.values() for m in rows.values())
    frozen = [pos["ve_rank1"]["weak_position_frozen_host_fraction"],
              neg["ve_rank1"]["weak_position_frozen_host_fraction"]]
    desc += [
        "",
        "## 算子和证据边界",
        "",
        "Soft-Visible CIE 在相同 FDFD 背景上采用端口 TSVD 可见模式、投影 Fourier 暗模式和可释放可见系数。"
        "固定 β=2，使用复 Möbius 状态残差及精确电流块最小二乘。"
        "共享非色散导电材料和 TV，按频归一电流目标，再用全部原始训练端口选择。",
        "",
        "两阶段 DBIM 与主 VE 使用相同的 ROI 增量参数和 TV。"
        "主 VE 以秩一投影的数据能量归一搜索目标，始终独立执行全原始训练审计。"
        f"真弱体位置与冻结宿主掩码的离线加权重叠为阳性 {frozen[0]:.1%}、阴性 {frozen[1]:.1%}。",
        "",
        f"所有入选材料另用未消元全域 FDFD 重算五频全部端口。相对差最大 {emax:.2e}。"
        "高损耗 B_high 没有晋级。五个频率、10% 噪声与两次正负运行均属于同一件闭壳配对，"
        "本结论限于该模型、原网格误差与实付预算。",
        "",
        "[机器可读分数](gate1_multiband/SCORES.json) · "
        "[阳性材料图](gate1_multiband/ld26_shell_A_5f__slab.png) · "
        "[阳性腔内图](gate1_multiband/ld26_shell_A_5f__cavity.png) · "
        "[阴性材料图](gate1_multiband/ld26_shell_A_null_5f__slab.png) · "
        "[阴性腔内图](gate1_multiband/ld26_shell_A_null_5f__cavity.png)",
        "",
        "在 Gate 0 原始数组与盲波束已生成的工作区，用项目 Python 运行 "
        "`gate1_multiband.py`。补充混合臂使用 `--blend-only`。"
        "`gate1_multiband_score.py` 从保存数组重算全部指标、图和报告。",
    ]
    pure = [pos["ve_rank1"], neg["ve_rank1"]]
    if all(m["selected_audit_index"] == 0 for m in pure):
        desc[4:4] = [
            "盲 VE 的阳性和阴性都选回 Stage 1 原宿主。"
            f"在分别审计的 {pure[0]['original_audits']} 和 {pure[1]['original_audits']} 个材料中，"
            "补集增量未产生更低的原始训练复端口误差。",
            "",
        ]
    (HERE / "GATE1_MULTIBAND_ZH.md").write_text("\n".join(desc) + "\n")


def main():
    all_metrics = {}
    full_waves = make_waves(frequencies=FREQ5)
    supplement = all((OUTPUT / f"{name}__{BLEND}.npz").is_file() for name in CASES)
    arms = ARMS + ((BLEND,) if supplement else ())
    for name in CASES:
        all_metrics[name] = {}
        positive = "_null_" not in name
        with np.load(HERE / "output/raw" / f"{name}.npz", allow_pickle=False) as raw:
            panels = {}
            for arm in arms:
                base = OUTPUT / f"{name}__{arm}"
                with np.load(base.with_suffix(".npz"), allow_pickle=False) as save:
                    met, panels[arm] = score(save, raw, positive)
                    met["unreduced_forward_relative_error"] = check_unreduced(save, full_waves)
                    summary = json.loads(base.with_suffix(".json").read_text())
                    key = summary["audit_selected"]
                    assert summary["history"][key]["paid_wall_s"] <= BUDGET
                    np.testing.assert_allclose(met["train"]["observed_rel"],
                                               summary["history"][key]["original_train_rel"], rtol=2e-11)
                    met["charged_wall_s"] = summary["total_wall_s"]
                    met["selected_paid_wall_s"] = summary["history"][key]["paid_wall_s"]
                    met["original_audits"] = summary["audit_count"]
                    met["selected_audit_index"] = key
                    all_metrics[name][arm] = met
            title = "Five-band closed shell, weak core present" if positive else "Five-band closed shell, core removed"
            draw_maps(name, raw, panels, 7., title, "slab")
            draw_maps(name, raw, panels, 1.5, title, "cavity")
    gates = decide(all_metrics, "ve_rank1")
    payload = {"observations": all_metrics, "formal_baselines": list(FORMAL_BASELINES), "gate_tests": gates,
               "soft_visible_comparison": decide(all_metrics, "ve_rank1", ("soft_visible_cie",)),
               "gate_verdict": "PASS_CASE" if all(gates.values()) else "NO_GO_CASE"}
    if supplement:
        payload["supplementary_blended_gate_tests"] = decide(all_metrics, BLEND)
    write_json(OUTPUT / "SCORES.json", payload)
    write_report(all_metrics, arms, payload)
    print(json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
