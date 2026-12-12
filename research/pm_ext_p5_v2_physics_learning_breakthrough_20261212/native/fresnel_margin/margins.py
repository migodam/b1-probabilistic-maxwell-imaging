"""Offline stability of frozen TP wave rankings. No forward model or parameter fit."""
import csv
import json
import os
from pathlib import Path
from time import perf_counter, process_time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

OUT = Path(__file__).resolve().parent
STUDY = OUT.parents[1]
ROOT = STUDY.parents[1]
STRICT = STUDY / "fresnel_strict"
SEAL = ROOT / ".artifacts" / STUDY.name / STRICT.name
VAULT = ROOT / ".artifacts/port_maxwell_gpu_fresnel_20261207"
OLD = STUDY.parent / "port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv"
TARGETS = {"target-01": "TwoCubes", "target-03": "CubeSpheres"}
TONES = (7500, 7750, 8000)
ARMS = "BCD"
SHAPE = (6561, 5)
TOL = 1.e-11


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(name, data):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def check_close(x, y):
    if not np.isclose(x, y, rtol=0, atol=TOL):
        raise ValueError(f"Unexpected discrepancy {x} vs {y}")


def check_seals():
    # Only published, already graded end points. No fit, intermediate or material files.
    stamp = read(SEAL / "all_sealed.json")
    assert stamp["entries"] == read(SEAL / "primary_sealed.json")["entries"]
    assert stamp["start_epoch"] < stamp["primary_epoch"] <= stamp["end_epoch"]
    assert len(stamp["entries"]) == 6
    assert {(s["target"], s["arm"]) for s in stamp["entries"]} == {
        (t, arm) for t in TARGETS for arm in ARMS}
    table = {(r["target"], r["selection"], r["arm"]): r for r in rows(STRICT / "summary.csv")}
    assert len(table) == 12
    for s in stamp["entries"]:
        label, arm = TARGETS[s["target"]], s["arm"]
        r = table[label, "primary", arm]
        assert s["eligible"] and r["eligible"] == "True" and 0 < s["total_s"] <= 210
        check_close(float(r["clock_s"]), s["total_s"])
        assert int(r["step"]) == s["primary_step"]
        assert int(table[label, "common", arm]["step"]) == min(
            int(table[label, "primary", a]["step"]) for a in ARMS)
    return table


def tp_only(label):
    # d_fresnel_audit.raw_target, restricted to the TP file and IOP columns.
    t = np.loadtxt(VAULT / "raw" / f"{label}_TP.exp", usecols=(3, 0, 1, 2, 8, 9))
    assert t.shape == (45927, 6)
    t[:, 0] *= 1000
    k = np.rint(t[:, :4]).astype(np.int64)
    assert np.allclose(k, t[:, :4], atol=1e-5, rtol=0)
    k[:, [1, 3]] %= 360
    keep = np.isin(k[:, 0], TONES)
    keys = np.column_stack((k[keep], np.ones(sum(keep), dtype=int)))
    assert keys.shape == SHAPE and np.unique(keys, axis=0).shape == SHAPE
    assert all(sum(keys[:, 0] == f) == 2187 for f in TONES)
    y = t[keep, 4] + 1j * t[keep, 5]
    assert np.isfinite(y).all()
    return keys, y


def prediction(path, keys, y, score, historical=False):
    with np.load(path, allow_pickle=False) as src:
        k, a = src["keys"], src["waveform"]
        assert np.iscomplexobj(a)
        a = a.astype(np.complex128)
    assert np.iscomplexobj(a) and a.shape == (len(k),)
    if historical:
        keep = np.isin(k[:, 0], TONES) & (k[:, 4] == 1)
        k, a = k[keep], a[keep]
    assert k.shape == SHAPE and np.unique(k, axis=0).shape == SHAPE
    # Join in measured order by all five keys (frequency, source direction,
    # receiver angle, polarisation), never by a partial key or raw row number.
    lookup = {tuple(row): i for i, row in enumerate(k)}
    indices = [lookup[tuple(row)] for row in keys]
    assert np.array_equal(k[indices], keys) and np.isfinite(a).all()
    a = a[indices]
    check_close(np.linalg.norm(a-y) / np.linalg.norm(y), score)
    return a


def historical_prediction(t, label, keys, y):
    folder = VAULT / "colab_t4/fresnel_verified_sealed/iop_processed" / t / "dbim_continuation"
    r = read(folder / "sealed_receipt.json")
    assert (r["view"], r["target"], r["arm"], r["budget_s"], r["n"], r["width_mm"]) == (
        "iop_processed", t, "dbim_continuation", 210, 24, 160)
    assert r.get("center_z_mm", 0.) == 0.
    assert max(v["original_vie_residual_max"] for v in r["prediction_metadata"]) <= 1e-5
    q, = [v for v in rows(OLD) if v["target"] == label and v["view"] == r["view"]
          and v["arm"] == r["arm"] and float(v["z_mm"]) == 0.]
    return prediction(folder / "prediction.npz", keys, y, float(q["out_tp_rel_l2"]), True)


def energy(a):
    return np.vdot(a, a).real


def wrapped(t):
    return (t + np.pi) % (2*np.pi) - np.pi


def analyse(tag, y, a, b, freq, old, checks, gains, tones):
    """a is the comparator. Positive S means B wins. vdot conjugates its first argument."""
    Y, d = energy(y), b-a
    aa, bb = energy(a-y), energy(b-y)
    A, c = energy(a)-energy(b), np.vdot(d, y)
    S = aa-bb
    check_close(S/Y, (A+2*c.real)/Y)
    assert Y > 0 and energy(d) > 0 and S != 0  # the ten observed pairs
    out = dict(**tag, winner="B" if S > 0 else tag["reference"],
               base_error=np.sqrt(aa/Y), new_error=np.sqrt(bb/Y),
               difference_pp=100*(np.sqrt(aa/Y)-np.sqrt(bb/Y)),
               y_energy=Y, A_over_Y=A/Y, Re_c_over_Y=c.real/Y, Im_c_over_Y=c.imag/Y,
               S_over_Y=S/Y, separation=np.sqrt(energy(d)/Y))

    def validate(kind, eta, predicted, angle=None):
        def signed_gap(u):
            w = y + u*eta if angle is None else np.exp(1j*u*angle)*y
            return (energy(a-w)-energy(b-w))/Y
        lhs, rhs = energy(a-(y+eta))/Y, energy(b-(y+eta))/Y
        err, norm = abs(lhs-rhs), np.sqrt(energy(eta)/Y)
        check_close(norm, predicted)
        check_close(err, 0.)
        check_close(signed_gap(1.), 0.)
        before, after = signed_gap(.99), signed_gap(1.01)
        assert S*before > 0 and S*after < 0
        checks.append(dict(**tag, model=kind, radius=predicted, actual_norm=norm,
                           norm_gap=abs(predicted-norm), tie_a_sse_over_Y=lhs,
                           tie_b_sse_over_Y=rhs, tie_gap=err, S99_over_Y=before, S101_over_Y=after))
        return predicted

    alpha = -S/(2*energy(d))
    out["additive_coefficient"] = alpha
    out["absolute_radius"] = validate("additive", alpha*d, abs(S)/(2*np.sqrt(Y*energy(d))))
    cuts = [freq == f for f in TONES]
    part = []
    for f, ix in zip(TONES, cuts):
        z = np.vdot(d[ix], y[ix])
        v = energy(a[ix]-y[ix])-energy(b[ix]-y[ix])
        part.append(v/Y)
        tones.append(dict(**tag, MHz=f, n=int(ix.sum()), Y_fraction=energy(y[ix])/Y,
                          S_over_Y=v/Y, Re_c_over_Y=z.real/Y, Im_c_over_Y=z.imag/Y,
                          phase_slope_per_rad=-2*z.imag/Y))
    check_close(sum(part), S/Y)
    for kind, fs, masks in (("common_gain", ("all",), (np.ones(len(y), dtype=bool),)),
                            ("per_tone_gain", TONES, cuts)):
        n = np.array([energy(y[m]) for m in masks])
        h = np.array([np.vdot(d[m], y[m]) for m in masks])
        D = np.sum(abs(h)**2/n)
        assert D > 0
        e = -S*h.conj()/(2*D*n)
        eta = np.empty_like(y)
        for f, m, eps in zip(fs, masks, e):
            eta[m] = eps*y[m]
            gains.append(dict(**tag, model=kind, MHz=f, error_real=eps.real, error_imag=eps.imag,
                              error_abs=abs(eps), gain_abs=abs(1+eps), gain_phase_deg=np.angle(1+eps, deg=True)))
        out[kind+"_radius"] = validate(kind, eta, abs(S)/(2*np.sqrt(Y*D)))
    assert out["absolute_radius"] <= out["per_tone_gain_radius"]+TOL
    assert out["per_tone_gain_radius"] <= out["common_gain_radius"]+TOL
    out["phase_slope_per_rad"] = -2*c.imag/Y
    out["phase_min_S_over_Y"] = (A-2*abs(c))/Y
    out["phase_max_S_over_Y"] = (A+2*abs(c))/Y
    for sign, field in ((-1, "phase_min_S_over_Y"), (1, "phase_max_S_over_Y")):
        w = sign*np.exp(-1j*np.angle(c))*y
        check_close((energy(a-w)-energy(b-w))/Y, out[field])
    out["phase_reachable"] = bool(abs(A) <= 2*abs(c))
    if out["phase_reachable"]:
        t = np.arccos(-A/(2*abs(c)))
        theta, other = sorted([wrapped(-np.angle(c)+v) for v in (t, -t)], key=abs)
        check_close((A+2*(np.exp(1j*other)*c).real)/Y, 0.)
        out["phase_signed_deg"] = np.degrees(theta)
        out["phase_abs_deg"] = abs(np.degrees(theta))
        out["phase_other_deg"] = np.degrees(other)
        out["phase_radius"] = validate("phase", np.expm1(1j*theta)*y, 2*np.sin(abs(theta)/2), theta)
        assert out["phase_radius"]+TOL >= out["common_gain_radius"]
    else:
        out.update(phase_signed_deg="", phase_abs_deg="", phase_other_deg="", phase_radius="")
    if old:
        for key in ("base_error", "new_error", "difference_pp", "absolute_radius",
                    "per_tone_gain_radius", "common_gain_radius"):
            check_close(out[key], float(old[key]))
        check_close(S/Y, -float(old["delta_squared"]))
    return out


def run():
    table = check_seals()
    previous = {(v["target"], v["selection"], v["reference"]): v
                for v in rows(STRICT / "paired.csv") if v["candidate"] == "B"}
    assert len(previous) == 8
    data, checks, gains, tones = [], [], [], []
    for t, label in TARGETS.items():
        keys, y = tp_only(label)
        for selection in ("primary", "common"):
            predictions, steps = {}, {}
            for arm in ARMS:
                r = table[label, selection, arm]
                assert int(r["n_tp"]) == len(y)
                assert r["observation_id"] == f"fresnel3d_{label}_iop_processed"
                steps[arm] = int(r["step"])
                same = r["step"] == table[label, "primary", arm]["step"]
                file = "primary.npz" if same else "common.npz"
                predictions[arm] = prediction(SEAL/t/arm/file, keys, y, float(r["out_tp"]))
            if selection == "primary":
                predictions["T4"] = historical_prediction(t, label, keys, y)
                steps["T4"] = ""
            for arm in ("C", "D", "T4") if selection == "primary" else ("C", "D"):
                tag = dict(target=label, selection="historical" if arm == "T4" else selection,
                           reference=arm, candidate="B", ref_step=steps[arm], B_step=steps["B"])
                old = previous[label, selection, arm] if arm != "T4" else None
                data.append(analyse(tag, y, predictions[arm], predictions["B"], keys[:, 0],
                                    old, checks, gains, tones))
    data.sort(key=lambda v: ("primary", "common", "historical").index(v["selection"]))
    for file, items in [("margins.csv", data), ("witnesses.csv", checks),
                        ("gain_errors.csv", gains), ("tone_terms.csv", tones)]:
        write(file, items)
    for v in data:
        print(v["target"], v["selection"], v["reference"],
              *(round(v[k]*100, 5) for k in ("absolute_radius", "common_gain_radius", "per_tone_gain_radius")),
              v["phase_signed_deg"], v["phase_other_deg"])
    print("witnesses", len(checks), "max gaps", *(max(v[k] for v in checks) for k in ("tie_gap", "norm_gap")))
    return data


def draw(data):
    import tempfile
    # The script writes only local summaries. Matplotlib's font cache is transient.
    with tempfile.TemporaryDirectory(dir=OUT) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from matplotlib.font_manager import FontProperties, fontManager
        cjk = Path("/System/Library/Fonts/STHeiti Medium.ttc")
        if cjk.exists():
            cjk_font = FontProperties(fname=str(cjk))
        else:
            cjk_font = FontProperties(family=["Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "SimHei"])
        ink, muted, line = "#142D44", "#465F76", "#C9D4DF"
        green, orange, purple = "#07675D", "#AC411B", "#654598"
        fig = plt.figure(figsize=(13.8, 8.30), facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, 1380), ylim=(830, 0))
        ax.axis("off")

        def text(x, y, s, size=11, color=ink, weight="normal", ha="left", cn=False):
            opts = dict(fontproperties=cjk_font) if cn else dict(fontfamily="DejaVu Sans", weight=weight)
            ax.text(x, y, s, va="center", ha=ha, color=color, fontsize=size, **opts)

        def rect(x, y, w, h, c):
            ax.add_patch(Rectangle((x, y), w, h, fc=c, ec="none"))

        def seg(x, y, X, Y, c=line, width=.8):
            ax.plot([x, X], [y, Y], color=c, linewidth=width, solid_capstyle="round")

        text(36, 30, "FRESNEL  3D     /     TP     7.50   ·   7.75   ·   8.00 GHz", 11, green, "bold")
        text(1342, 30, "2 OBJECTS    /    6,561 COMPLEX CHANNELS EACH", 10, muted, "bold", "right")
        text(34, 72, "共同的实测参考波要改变多少，才能让两种预测打平？", 22, cn=True)
        text(36, 113, "误差差值为对照减 B，正值表示 B 更准。三类半径均按整条复波的相对变化量计，条长共用 0–50% 刻度。", 12, muted, cn=True)
        seg(36, 138, 1344, 138, ink, 1.3)
        for x, name, ha in [(40,"实物","left"), (226,"对照","center"), (373,"差值（百分点）","right")]:
            text(x, 163, name, 11, muted, ha=ha, cn=True)
        cols = [(405,"任意加性","absolute_radius","#BEDFD9"),
                (586,"分频复增益","per_tone_gain_radius","#BFD8EF"),
                (767,"共同复增益","common_gain_radius","#C9C8EF")]
        for x, name, key, col in cols:
            text(x+80, 163, name+"（%）", 11, muted, ha="center", cn=True)
        text(1148, 163, "仅共同相位，最近打平角（度）", 11, muted, ha="center", cn=True)
        origin, scale = 1112, 6.3
        for mode, title, top in [("primary","主时钟  ·  210 秒内完成预测",188),
                                 ("common","共同步数  ·  各实物取三臂共同完成的更新次数",414),
                                 ("historical","异机参考  ·  主时钟 B 与历史 T4 续推",640)]:
            rect(36, top, 1308, 30, "#E7EFF4")
            text(43, top+15, title, 11, cn=True)
            for ang in (-20, 0, 20):
                text(origin+scale*ang, top+15, f"{ang:+d}°" if ang else "0°", 9.5, muted, ha="center")
            block = [v for v in data if v["selection"] == mode]
            for i, v in enumerate(block):
                y = top+54+i*44
                if i > 0:
                    seg(36, y-22, 1344, y-22, "#DFE6EC")
                text(40, y, v["target"], 11, ink, "bold")
                text(226, y, v["reference"], 11, muted, "bold", "center")
                delta = v["difference_pp"]
                text(363, y, f"{delta:+.3f}", 12, green if delta > 0 else orange, "bold", "right")
                for x, name, key, col in cols:
                    pct = 100*v[key]
                    rect(x, y-13, 160, 26, "#F2F6F8")
                    rect(x, y-13, 160*pct/50, 26, col)
                    text(x+148, y, f"{pct:.3f}", 11.5, ink, "bold", "right")
                if v["phase_reachable"]:
                    deg = v["phase_signed_deg"]
                    seg(origin-20*scale,y, origin+20*scale,y)
                    seg(origin,y-6,origin,y+6,muted,1.2)
                    pos = origin+scale*deg
                    seg(origin,y,pos,y,purple,2.)
                    ax.scatter([pos],[y],s=35,color=purple,zorder=4)
                    text(1341,y,f"{deg:+.3f}°",11,purple,"bold","right")
                else:
                    text(988,y,"任意共同相位下 B 均胜",11,purple,cn=True)
        seg(36, 768, 1344, 768, ink, 1.1)
        text(36, 799, "角度正负表示实测复波的旋转方向。每行固定同一对预测。打平半径是最不利扰动的边界，仪器实际误差尚未知。", 11, muted, cn=True)
        fig.savefig(OUT/"margins.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    start, cpu = perf_counter(), process_time()
    result = run()
    print(f"Analysis {perf_counter()-start:.3f} s wall, {process_time()-cpu:.3f} s CPU")
    draw(result)
    print(f"Including figure {perf_counter()-start:.3f} s wall, {process_time()-cpu:.3f} s CPU")
