"""Compare saved CPU holdouts with the existing precision-checked Metal engine."""

import argparse
from time import perf_counter

from reference_inventory import OUT, SIGMA, VECTOR_CASES, archive_dict, rms
from score_vector_cases import dump_record, enable_metal_scoring, reserve_mac_memory_slot, vector_score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=VECTOR_CASES, default=VECTOR_CASES[0])
    a = p.parse_args()
    key = f"{a.case}__R2__known_rf_matched__full__dbim.npz"
    candidate = OUT/"predictions"/key
    evidence = OUT/"scores"/key
    result_file = OUT/"metal_scoring_qualification.json"
    reserve_mac_memory_slot("Paper 1 Metal 评分精度对照")
    if not (candidate.is_file() and evidence.is_file()):
        p.error("Run the CPU score of the first three-dimensional candidate first")
    try:
        enable_metal_scoring()
        start = perf_counter()
        baseline = archive_dict(evidence)
        grids = tuple(sorted(int(k.split("_n")[-1]) for k in baseline if k.startswith("H2_predicted_n"))[-2:])
        _, metal = vector_score(a.case, archive_dict(candidate)["material"], "normalized", grids, 31, "full")
        difference = {k: rms(metal[k]-baseline[k])/SIGMA for k in metal if "_predicted_n" in k}
        elapsed = perf_counter()-start
        maximum = max(difference.values())
        result = {"matched_cpu_waves":bool(maximum <= 1e-4), "replay_wall_seconds":elapsed,
                  "maximum_wave_difference_sigma":maximum, "blocks":difference,
                  "source_cpu_waves":str(evidence.relative_to(OUT)), "scoring_grids":grids}
    except (ArithmeticError, OSError, RuntimeError, ImportError, ValueError) as exc:
        result = {"matched_cpu_waves":False, "error":f"{type(exc).__name__}: {exc}"}
    dump_record(result_file, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
