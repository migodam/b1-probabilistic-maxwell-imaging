"""Offline scoring. Requires both fixed-order-range and adaptive seals."""
from a_run import (np, F, SIGMA, IDS, WORK, CASES, EVIDENCE, read_local, parent, vf, json)
from time import perf_counter
from collections import defaultdict


def score():
    for obs in IDS:
        for path in ["seal", "extended"]:
            assert (WORK / path / (obs+".npz")).is_file()
    out = WORK / "scores"
    out.mkdir(exist_ok=True, parents=True)
    rows, poles, fits, costs = [], [], [], []
    for obs in IDS:
        tt = perf_counter()
        estimate = read_local(obs)
        meta = {}
        for path, prefix in [("seal", "vf"), ("extended", "adaptive")]:
            payload = json.loads((WORK / path / (obs+".json")).read_text())
            meta[prefix] = payload["meta"]
            selected = meta[prefix]["selected"]
            choice = next(item for item in payload["rows"] if item["selected"])
            assert choice["certified"] and choice["order"] == selected
            n = meta[prefix]["n"]
            with np.load(WORK / path / (obs+".npz"), allow_pickle=False) as z:
                assert int(z["selected"]) == selected and np.array_equal(z["frequency_hz"], F)
                pole = z[f"poles_{selected}"]
                for tag, key in [("pre", "pre"), ("pr", "coeff")]:
                    c = z[f"{key}_{selected}"]
                    u = vf.matrices(vf.basis(1j*F/1e9, pole)@c, n)
                    if tag == "pr":
                        assert vf.audit(pole, c, n)[0]["certified"]
                    np.testing.assert_allclose(u, z[f"third_arm_vf_{tag}"], rtol=1e-11, atol=1e-11)
                    estimate["methods"][f"third_arm_{prefix}_{tag}"] = u
                for idx, p in enumerate(pole):
                    poles.append(dict(obs=obs, rule=prefix, order=selected, representative=idx+1,
                                      real_ghz=p.real, imag_ghz=p.imag, Q=abs(p)/(-2*p.real) if p.imag else "",
                                      halfwidth_mhz=-1000*p.real))
            fits.append(dict(rule=prefix, **choice))
        with np.load(CASES / obs / "raw.npz", allow_pickle=False) as raw:
            measures, points = parent.score(estimate, raw["offline_target_q"], raw["offline_background_q"],
                                             raw["offline_x_holdout"], n, SIGMA, False)
        # Compare baseline arrays to the original matched replay, offline only.
        original = CASES / obs / "matched.npz"
        replay = None
        if original.exists():
            with np.load(original, allow_pickle=False) as old:
                replay = max(float(np.max(np.abs(points[k]-old[k])))
                             for k in ("third_arm_local_gls_q", "third_arm_band_gls_q"))
                if replay > 2e-6:
                    raise ArithmeticError(f"baseline changed on {obs}: {replay}")
        for r in measures:
            if not r["method"].startswith("third_arm"):
                continue
            method = r["method"].removeprefix("third_arm_")
            family = method.split("_")[0]
            m = meta.get(family)
            elapsed = estimate["seconds_local"]
            if family == "band":
                elapsed = estimate["seconds_total"]
            elif m:
                elapsed += m["model_select_s"]
            r.pop("seconds_solver")
            rows.append(dict(obs=obs, n=n, method_id=method, pass_5pct=int(r["q_delta_worst_pct"]<=5),
                             order=m["selected"] if m else "", wall_s=elapsed, modeled_acq_s=.008*(5+141*n),
                             **r))
        np.savez_compressed(out / (obs+".npz"), **points)
        costs.append(dict(obs=obs, offline_score_s=perf_counter()-tt, archived_replay_max_abs=replay))
    parent.write_csv(EVIDENCE/"a_objects.csv", rows)
    parent.write_csv(EVIDENCE/"a_poles.csv", poles)
    parent.write_csv(EVIDENCE/"a_selected.csv", fits)
    parent.write_csv(EVIDENCE/"a_offline_costs.csv", costs)
    groups = defaultdict(list)
    for r in rows:
        groups[r["method_id"]].append(r)
    summary = []
    for method, records in groups.items():
        def vals(k):
            return np.array([r[k] for r in records])
        values = vals("q_delta_worst_pct")
        item = dict(method=method, passed=sum(r["pass_5pct"] for r in records), total=len(records),
                    max_q_pct=max(values), worst_id=records[np.argmax(values)]["obs"],
                    median_max_q_pct=np.median(values), median_median_q_pct=np.median(vals("q_delta_median_pct")),
                    max_x_pct=max(vals("x_held_worst_pct")), median_wall_s=np.median(vals("wall_s")),
                    sum_wall_s=sum(vals("wall_s")), modeled_acq_s=sum(vals("modeled_acq_s")),
                    ab_competing=sum(vals("enumerable_multiple_bins")),
                    wrong_proxy=sum(vals("false_selected_branch_bins")),
                    reject_all=sum(vals("c_revised_all_reject_bins")),
                    nonpassive_bins=sum(vals("nonpassive_bins")))
        summary.append(item)
        print(item)
    parent.write_csv(EVIDENCE/"a_summary.csv", summary)


if __name__ == "__main__":
    score()
