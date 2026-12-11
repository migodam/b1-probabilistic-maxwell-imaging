"""Re-score fixed 6³ material estimates on the actual 12³ generating labels."""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parents[1] / ".artifacts"
INPUT = ARTIFACTS / "port_maxwell_highq_parasitic_20261209/closed_modal"
REPLAY = ARTIFACTS / HERE.name


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    with (HERE / "evidence" / (name + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def subdivide(volume):
    fine = volume
    for axis in range(3):
        fine = np.repeat(fine, 2, axis=axis)
    return fine


def metrics(volume, truth):
    target, estimate = truth >= .5, volume >= .5
    return np.linalg.norm(volume - truth) / np.linalg.norm(truth), (estimate & target).sum() / (estimate | target).sum()


def sample(case, object_id, path, truth, fine_truth):
    index = int(object_id.split("_")[-1]) - 1
    with np.load(path, allow_pickle=False) as archive:
        estimate = archive["x"].reshape(6, 6, 6)
    coarse_l2, coarse_iou = metrics(estimate, truth[index])
    fine_l2, fine_iou = metrics(subdivide(estimate), fine_truth[index])
    return dict(object_id=object_id, case=case, coarse_rel_l2=coarse_l2, fine_rel_l2=fine_l2,
                coarse_iou=coarse_iou, fine_iou=fine_iou)


def run():
    with np.load(INPUT / "sealed.npz", allow_pickle=False) as archive:
        truth, fine_truth, fine_axes = archive["truth"], archive["truth_fine"], archive["fine_axes"]
    with np.load(INPUT / "legal.npz", allow_pickle=False) as archive:
        axes = archive["axes"]
    np.testing.assert_allclose(fine_axes.reshape(3, 6, 2).mean(axis=2), axes, atol=1e-14, rtol=0)
    rows = []
    for family, prefix in (("closed75", "e_closed75"), ("closed75_phasor", "e_closed75_phasor")):
        scores = read(HERE / "evidence" / (prefix + "_endpoints.csv"))
        for row in scores:
            if row["score_status"] != "scored":
                continue
            i = int(row["object_id"].split("_")[-1]) - 1
            path = REPLAY / family / "protected_endpoints" / f"{row['case']}_{i:02d}.npz"
            result = sample(row["case"], row["object_id"], path, truth, fine_truth)
            np.testing.assert_allclose(result["coarse_rel_l2"], float(row["rel_l2"]), atol=1e-14, rtol=0)
            rows.append(dict(family=family, observation_id=row["parent_observation_id"], **result))
    for later, folder in ((False, "stopping"), (True, "stopping_replay")):
        prefix = "e_vvna_both_stages" + ("_repeat" if later else "")
        scores_path = HERE / "evidence" / (prefix + ".csv")
        if not scores_path.is_file():
            continue
        for row in read(scores_path):
            if row["scored"] != "True":
                continue
            i = int(row["object_id"].split("_")[-1]) - 1
            path = REPLAY / folder / f"p4_k20_s{row['snr']}_r2_l1_{i:02d}_{row['method']}.npz"
            result = sample(row["snr"] + "dB_" + row["method"], row["object_id"], path, truth, fine_truth)
            np.testing.assert_allclose(result["coarse_rel_l2"], float(row["rel_l2"]), atol=1e-14, rtol=0)
            rows.append(dict(family=folder, observation_id=row["observation_id"], **result))
    save("e_fine_material_objects", rows)
    groups = []
    for (family, case) in dict.fromkeys((r["family"], r["case"]) for r in rows):
        group = [r for r in rows if (r["family"], r["case"]) == (family, case)]
        values = {}
        for key in ("coarse_rel_l2", "fine_rel_l2", "coarse_iou", "fine_iou"):
            data = [r[key] for r in group]
            lo, middle, hi = np.percentile(data, (25, 50, 75))
            values.update({key + "_q25": lo, key + "_median": middle, key + "_q75": hi})
        groups.append(dict(family=family, case=case, n=len(group), **values))
    save("e_fine_material_summary", groups)


if __name__ == "__main__":
    run()
