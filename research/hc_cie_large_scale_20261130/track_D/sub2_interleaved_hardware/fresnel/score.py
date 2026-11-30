"""Score sealed prediction arrays and aggregate by physical configuration."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json

from common import ARMS, HERE, LAYOUTS, LIGHT_CAP, PREFIX_CAP, RAW_CAP, SPLITS, json_write, load, np
from predict import CALIBRATION_FORMS, ENDPOINTS
from scipy.stats import binomtest

TIE = 1e-12
BOOTSTRAP_SEED = 20261130
BOOTSTRAP_SIZE = 40000


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def comparison(predicted, measured):
    truth_norm = np.linalg.norm(measured)
    pred_norm = np.linalg.norm(predicted)
    assert truth_norm > 0 and np.isfinite(predicted).all()
    inner = np.vdot(predicted, measured)
    coherence = float(min(1, abs(inner)/max(pred_norm*truth_norm, 1e-300)))
    gain = inner/pred_norm**2 if pred_norm else 0j
    uncalibrated = float(np.linalg.norm(predicted-measured)/truth_norm)
    scalar_diagnostic = float(np.linalg.norm(gain*predicted-measured)/truth_norm)
    assert abs(scalar_diagnostic**2-(1-coherence**2)) < 1e-9
    return dict(error=uncalibrated, amp_ratio=float(pred_norm/truth_norm), coherence=coherence,
                oracle_scalar_error=scalar_diagnostic, oracle_gain_real=float(gain.real),
                oracle_gain_imag=float(gain.imag))


def verify_case(case, held, evaluation):
    observed, keys = held["observed"], held["keys"]
    original_rows = held["px"]
    assert np.array_equal(original_rows >= 0, observed)
    assert np.array_equal(np.sort(original_rows[observed]), np.arange(case["raw_count"]))
    ids = np.ix_(evaluation["receiver_ids"], evaluation["source_ids"])
    holds = [held[s] for s in SPLITS]
    all_held = np.logical_or.reduce(holds)
    held_keys = set(keys[all_held])
    assert int(sum(s.sum() for s in holds)) == len(held_keys)
    tx = held["tx_angles"]
    rx = held["rx_angles"]
    double = held["double"]
    assert all(np.array_equal(held[s][ids], evaluation[s]) for s in SPLITS)
    for layout in LAYOUTS:
        training = held[layout]
        assert not (set(keys[training]) & held_keys)
        assert not np.any(training & ~observed)
        assert len(set(keys[training])) == training.sum() == case["geometry"][layout]["count"]
        assert not np.any(training[:, double.any(axis=0)])
        assert not np.any(training[double.any(axis=1)])
        if case["source_radius_m"] == case["receiver_radius_m"]:
            held_positions = np.union1d(tx[double.any(axis=0)], rx[double.any(axis=1)])
            train_positions = np.union1d(tx[training.any(axis=0)], rx[training.any(axis=1)])
            assert not np.intersect1d(held_positions, train_positions).size
    assert held["continuous"].sum() == held["interleaved"].sum()
    assert np.all(held["Y"][~all_held[ids]] == 0)


def score_case(case, out, views):
    evaluation = load(out/"evaluation_geometry"/f"{case['case']}.npz")
    held = load(out/"held_fields"/f"{case['case']}.npz")
    verify_case(case, held, evaluation)
    num_rows = []
    box_tolerance = 32*np.spacing(20.)
    hardware_receipts = set()
    for layout in LAYOUTS:
        for arm in ARMS:
            key = f"{case['case']}__{layout}__{arm}.npz"
            run = load(out/"runs"/key)
            predicted = load(out/"predictions"/key)
            run_info = json.loads(str(run["receipt"]))
            pred_info = json.loads(str(predicted["receipt"]))
            execution_platform = "XINAN" if run_info.get("affinity")=="ffff0000" else "Mac"
            hardware_receipts.add(execution_platform)
            assert all(np.array_equal(predicted[s], evaluation[s]) for s in SPLITS)
            assert np.array_equal(predicted["source_ids"], evaluation["source_ids"])
            assert np.array_equal(predicted["receiver_ids"], evaluation["receiver_ids"])
            for view in views:
                endpoint = run_info[f"{view}_endpoint"]
                out_row = dict(case=case["case"], year=case["year"], cluster=case["cluster"], tier=case["tier"],
                               file=case["file"], GHz=case["frequency_GHz"], layout=layout,
                               arm=arm, endpoint=view, hardware=execution_platform,
                               train_n=case["geometry"][layout]["count"],
                               raw_status=run_info["raw_status"], prediction_status=pred_info[view]["status"],
                               last_raw_step=run_info["last_step"],
                               last_raw_stage=run_info["last_stage"]+1)
                if endpoint is not None:
                    material = run[f"m_{view}"]
                    # NIE clips in transformed contrast before its inverse map.
                    assert np.isfinite(material).all()
                    assert np.min(material) >= -box_tolerance and np.max(material)<=20+box_tolerance
                    run_cpu = run_info["raw_cost"]["cpu"]
                    run_wall = run_info["raw_cost"]["wall"]
                    correction = run_info["light_cost"]
                    raw_limit = run_info.get("raw_limit_seconds",RAW_CAP)
                    cap = {"raw":raw_limit,"raw10_prefix":RAW_CAP,"light":PREFIX_CAP}[view]
                    pre_cpu = min(cap,run_cpu)
                    corr_cost = correction.get("spent", {}).get("cpu", 0)
                    corr_wall = correction.get("spent", {}).get("wall", 0)
                    out_row.update(train_error=endpoint["residual"], train_objective=endpoint["phi"],
                                   selected_cpu=endpoint["available_CPU"], selected_step=endpoint["step"],
                                   selected_stage=endpoint["stage"]+1,
                                   air_selected=bool(not np.any(material)), saturated_fraction=float(np.mean(material>=20-1e-9)),
                                   actual_raw_cpu=run_cpu, actual_raw_wall=run_wall,
                                   load_cpu=run_info["input_loading"]["cpu"], load_wall=run_info["input_loading"]["wall"],
                                   actual_light_append_cpu=corr_cost, actual_light_append_wall=corr_wall,
                                   budgeted_selection_prefix_cpu=pre_cpu,
                                   budgeted_endpoint_cpu=pre_cpu + (min(corr_cost, LIGHT_CAP) if view=="light" else 0),
                                   light_status=correction.get("status", ""), light_accepted=correction.get("selected_correction", False),
                                   prediction_cpu=pred_info[view].get("spent",{}).get("cpu"),
                                   prediction_wall=pred_info[view].get("spent",{}).get("wall"),
                                   prediction_reused=pred_info[view].get("reused_deterministic_solve", False),
                                   physical_defect=pred_info[view].get("maximum_state_relative_defect"))
                for calibration in CALIBRATION_FORMS:
                    for split in SPLITS:
                        mask = evaluation[split]
                        assert mask.sum() == case["hold_counts"][split]
                        record = dict(out_row, calibration=calibration, split=split, hold_n=int(mask.sum()))
                        name = f"{calibration}_{view}"
                        if name in predicted:
                            record.update(comparison(predicted[name][mask], held["Y"][mask]))
                        num_rows.append(record)
    assert len(hardware_receipts) == 1, (case["case"], hardware_receipts)
    return num_rows


def paired_rows(scored):
    index = defaultdict(dict)
    for row in scored:
        summary = (row["case"], row["arm"], row["endpoint"], row["calibration"], row["split"])
        index[summary][row["layout"]] = row
    paired = []
    for pair in index.values():
        continuous, interleaved = (pair[layout] for layout in LAYOUTS)
        shared = ("case","year","cluster","tier","file","GHz","arm","endpoint","calibration","split","train_n","hold_n","hardware")
        row = {f: continuous[f] for f in shared}
        assert all(continuous[f] == interleaved[f] for f in shared)
        row.update(continuous_status=continuous["prediction_status"], interleaved_status=interleaved["prediction_status"],
                   continuous_training=continuous.get("train_error"), interleaved_training=interleaved.get("train_error"),
                   continuous=continuous.get("error"), interleaved=interleaved.get("error"))
        if row["continuous"] is not None and row["interleaved"] is not None:
            row["delta"] = row["continuous"]-row["interleaved"]
        paired.append(row)
    return paired


def means(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        group_id = tuple(row[k] for k in keys)
        groups[group_id].append(row)
    entries = []
    for group, members in sorted(groups.items()):
        stats = dict(zip(keys, group, strict=True))
        stats.update(expected=len(members), received=sum(row.get("delta") is not None for row in members))
        for field in ("continuous","interleaved","delta"):
            values = [row[field] for row in members if row.get("delta") is not None]
            stats[field] = float(np.mean(values)) if values else None
        entries.append(stats)
    return entries


def tally(values):
    return dict(wins=int(np.sum(values>TIE)), losses=int(np.sum(values<-TIE)),
                ties=int(np.sum(abs(values)<=TIE)))


def report_settings(averages, pairs):
    group_template = ("arm","endpoint","calibration","split")
    groups = sorted({tuple(row[f] for f in group_template) for row in averages})
    settings_rows = []
    for cohort in ("dielectric", "hybrid", "all_TM", "Fresnel2001", "Fresnel2005_dielectric"):
        def include(row):
            if cohort == "dielectric":
                return row["tier"] == "primary"
            if cohort == "hybrid":
                return row["tier"] == "model_mismatch"
            if cohort == "Fresnel2001":
                return row["year"] == "2001"
            if cohort == "Fresnel2005_dielectric":
                return row["year"] == "2005" and row["tier"] == "primary"
            return True
        for group in groups:
            choose = lambda row: include(row) and tuple(row[f] for f in group_template) == group
            all_mat = [row for row in averages if choose(row)]
            all_pairs = [row for row in pairs if choose(row)]
            valid_mat = [row for row in all_mat if row["delta"] is not None]
            delta = np.asarray([row["delta"] for row in valid_mat], float)
            sample_delta = np.asarray([row["delta"] for row in all_pairs if row.get("delta") is not None], float)
            condition_tally = tally(sample_delta)
            win_loss_tie = tally(delta)
            nonzero = win_loss_tie["wins"] + win_loss_tie["losses"]
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            values = dict(zip(group_template, group, strict=True))
            values.update(cohort=cohort, physical_expected=len(all_mat), physical_valid=len(delta),
                          sweep_conditions_expected=len(all_pairs), sweep_conditions_valid=len(sample_delta),
                          **win_loss_tie, sweep_wins=condition_tally["wins"],
                          sweep_losses=condition_tally["losses"], sweep_ties=condition_tally["ties"],
                          exact_sign_p=float(binomtest(win_loss_tie["wins"], nonzero).pvalue) if nonzero else None)
            if len(delta):
                boot = np.mean(rng.choice(delta,size=(BOOTSTRAP_SIZE,len(delta)),replace=True),axis=1)
                low,high = np.quantile(boot,[.025,.975]) if len(delta) > 1 else [None,None]
                values.update(mean_delta=float(np.mean(delta)), ci_95_low=low, ci_95_high=high,
                              continuous_mean=float(np.mean([row["continuous"] for row in valid_mat])),
                              interleaved_mean=float(np.mean([row["interleaved"] for row in valid_mat])))
            settings_rows.append(values)
    return settings_rows


def family_sensitivity(objects):
    keys = ("arm", "endpoint", "calibration", "split")
    experiment_groups = sorted({tuple(row[k] for k in keys) for row in objects})
    records = []
    for item in experiment_groups:
        matching = [row for row in objects if tuple(row[k] for k in keys) == item and row["delta"] is not None]
        old = [row["delta"] for row in matching if row["year"]=="2001"]
        foam = [row["delta"] for row in matching if row["year"]=="2005" and row["tier"]=="primary"]
        families = {
            "2001_configuration_median": old,
            "2005_dielectric_configuration_median": foam,
            "2005_all_TM_configuration_median": [row["delta"] for row in matching if row["year"]=="2005"],
            "2001_two_configs_and_2005_dielectric_collapsed": old + ([float(np.mean(foam))] if foam else []),
            "2001_and_2005_dielectric_both_collapsed": [float(np.mean(g)) for g in (old,foam) if g],
        }
        for family, values in families.items():
            if values:
                records.append(dict(zip(keys,item,strict=True), aggregation=family, units=len(values),
                                    mean_delta=float(np.mean(values)), median_delta=float(np.median(values)),
                                    **tally(np.asarray(values))))
    return records


def costs(rows, out, views):
    by_item = [row for row in rows if row["calibration"] == "multipole" and row["split"] == "double"]
    runs_only = [row for row in by_item if row["endpoint"] == "raw"]
    costs = dict(expected=len(runs_only), arm={}, predictions={}, hardware={},
                 totals=dict(raw_CPU=sum(row.get("actual_raw_cpu",0) for row in runs_only),
                             extra_light_CPU=sum(row.get("actual_light_append_cpu",0) for row in runs_only),
                             input_load_CPU=sum(row.get("load_cpu",0) for row in runs_only),
                             prediction_CPU=sum(row.get("prediction_cpu") or 0 for row in by_item
                                                if not row.get("prediction_reused"))))
    for arm in ARMS:
        subs = [row for row in runs_only if row["arm"] == arm]
        costs["arm"][arm] = dict(runs=len(subs), time_limit=sum(row["raw_status"]=="TIME_LIMIT" for row in subs),
                                 failures=sum(row["raw_status"]=="FAILED" for row in subs),
                                 schedule_finish=sum(row["raw_status"]=="SCHEDULE_COMPLETE" for row in subs),
                                 raw_air=sum(row.get("air_selected",False) for row in subs),
                                 raw_cpu_p50=float(np.median([row["actual_raw_cpu"] for row in subs if "actual_raw_cpu" in row])),
                                 light_accepted=sum(row.get("light_accepted",False) for row in subs),
                                 light_time_limit=sum(row.get("light_status")=="TIME_LIMIT" for row in subs),
                                 maximum_raw_stage=max(row["last_raw_stage"] for row in subs),
                                 last_stage_1=sum(row["last_raw_stage"]==1 for row in subs),
                                 last_stage_2=sum(row["last_raw_stage"]==2 for row in subs),
                                 last_stage_3=sum(row["last_raw_stage"]==3 for row in subs))
    for hardware in ("Mac","XINAN"):
        records = [row for row in runs_only if row["hardware"]==hardware]
        if not records:
            continue
        hardware_costs = dict(runs=len(records), raw_CPU=sum(row.get("actual_raw_cpu",0) for row in records),
                              extra_light_CPU=sum(row.get("actual_light_append_cpu",0) for row in records),
                              raw_cpu_p50_by_arm={})
        for arm in ARMS:
            samples = [row["actual_raw_cpu"] for row in records if row["arm"]==arm and "actual_raw_cpu" in row]
            hardware_costs["raw_cpu_p50_by_arm"][arm] = float(np.median(samples)) if samples else None
        costs["hardware"][hardware] = hardware_costs
    for view in views:
        subs = [row for row in by_item if row["endpoint"]==view]
        costs["predictions"][view] = dict(expected=len(subs), valid=sum(row["prediction_status"]=="PREDICTED" for row in subs),
                                          raw_air=sum(row.get("air_selected",False) for row in subs))
    json_write(out/"COSTS.json",costs)


def main():
    cli = ArgumentParser()
    cli.add_argument("--out", type=type(HERE), default=HERE)
    out = cli.parse_args().out
    seal = json.loads((out/"PREDICTION_SEAL.json").read_text())
    runs = json.loads((out/"RUN_SEAL.json").read_text())
    cases = json.loads((out/"CASES_AND_MASKS.json").read_text())
    views = seal.get("endpoint_labels",ENDPOINTS)
    assert seal["complete"] and len(seal["entries"]) == len(cases)*len(ARMS)*len(LAYOUTS)
    for collection, manifest in (("predictions",seal), ("runs", runs)):
        for name, row in manifest["entries"].items():
            assert (out/collection/name).stat().st_size == row["bytes"]

    scored = [row for case in cases for row in score_case(case, out, views)]
    paired = paired_rows(scored)
    keys = ("year","cluster","tier","arm","endpoint","calibration","split")
    frequencies = means(paired, keys+("GHz",))
    objects = means(frequencies, keys)
    stats = report_settings(objects, paired)
    write_csv(out/"PORT_SCORES.csv", scored)
    write_csv(out/"PAIRED_SWEEP_SCORES.csv", paired)
    write_csv(out/"PAIRED_FREQUENCY_SCORES.csv", frequencies)
    write_csv(out/"PAIRED_PHYSICAL_CONFIGURATIONS.csv", objects)
    write_csv(out/"PAIRED_STATISTICS.csv", stats)
    write_csv(out/"PAIRED_FAMILY_SENSITIVITY.csv", family_sensitivity(objects))
    costs(scored, out, views)
    scored_modes = (ARMS, views, CALIBRATION_FORMS, SPLITS)
    expected = len(cases)*int(np.prod(list(map(len,scored_modes))))
    assert len(paired) == expected
    json_write(out/"SCORE_RECEIPT.json", dict(eligible_conditions=len(cases), expected=expected,
                                             valid=sum(row.get("delta") is not None for row in paired),
                                             configurations=len(set(c["cluster"] for c in cases))))
    print("scored", len(scored), "layout rows,", len(paired), "matched differences", flush=True)


if __name__ == "__main__":
    main()
