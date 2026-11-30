"""Check two exposed 8λ runs that use zero virtual loss from the first sweep."""
import json

import numpy as np

from inputs import HERE, load_public, public_path
from cie import sqnorm, weak_prior
from score import score_observation, csv_rows


def main():
    root = HERE / "results"
    seal = json.loads((root / "confirmation" / "SEALED_PREDICTIONS.json").read_text())
    if seal["paid_candidates"] != 160:
        raise RuntimeError("The exposed probe is scored only after all confirmation predictions")
    config = json.loads((HERE / "FROZEN.json").read_text())
    probe = root / "lossless_probe"
    result = []
    for name in ("B_C11", "B_C16"):
        obs = public_path(name, .05)
        stem = f"{obs.stem}_b2zero"
        d = json.loads((probe / f"{stem}.json").read_text())
        paid = [p for p in d["history"] if p["kind"] == "original_audit" and p["qualified"]]
        best = min(paid, key=lambda r: r["phi"])
        data, meta = load_public(obs)
        with np.load(probe / f"{stem}.npz", allow_pickle=False) as z:
            material = z["material"]
            p = .5 * sqnorm(z["prediction"] - data["Y"]) / sqnorm(data["Y"]) + weak_prior(
                material, meta["coarse"])
            if abs(p - best["phi"]) > 1e-12 or not np.array_equal(material, z["candidates"][best["candidate"]]):
                raise ValueError(f"Paid selection mismatch in {stem}")
            peaks = np.max(z["candidates"], axis=1)
        row = dict(observation=obs.relative_to(HERE).as_posix(), file=stem, cpu=best["cpu_s"],
                   wall=best["wall_s"], method="b2zero", candidate=best["candidate"])
        scored = score_observation(probe, [row], config, False)[0]
        tested = [p["phi"] for p in paid if peaks[p["candidate"]] > 0]
        scored["nonzero_candidate_count"] = len(tested)
        scored["minimum_nonzero_phi"] = min(tested) if tested else ""
        result.append(scored)
    csv_rows(root / "lossless_probe.csv", result)
    synopsis = []
    for r in result:
        phi = (f"{r['minimum_nonzero_phi']:.3f}" if r["nonzero_candidate_count"]
               else "没有合格非零提议")
        synopsis.append(f"{r['object_id']}（{r['nonzero_candidate_count']} 个合格非零提议，"
                        f"其中最低 Φ {phi}，选择 Φ {r['phi']:.3f}，材料 L2 {r['rel_l2']:.3f}，"
                        f"IoU {r['iou']:.3f}，{r['cpu_s']:.1f} CPU 秒）")
    note = (
        "封存后在两个 8λ 的 5% 噪声已曝光观测上保持 210 秒上限，从第一扫即关闭虚损。"
        f"结果为{'、'.join(synopsis)}。这是两条已曝光的时间匹配复核，"
        "所用主机相同，外部负载另行发生。 [零损复核逐例账本](results/lossless_probe.csv)\n"
    )
    (root / "lossless_probe.md").write_text(note, encoding="utf8")


if __name__ == "__main__":
    main()
