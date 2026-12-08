"""Compare sealed Fresnel predictions and continuous-space material on common keys."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import qmc


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT / "research/port_maxwell_gpu_fresnel_20261207"
STORE = ROOT / ".artifacts/paper2_unified_benchmark_20261208"
sys.path[:0] = [str(HERE/"fresnel_interface"),str(PRIOR/"refine"),str(PRIOR)]
from fresnel_score import score
from run import by_group
from score import model_at, nominal_references, sphere_labels


TARGET = {"spheres": "target-00", "cylinder_centered": "target-02", "cylinder_aligned": "target-02"}
FAMILIES = {key: "spheres" if key == "spheres" else "cylinder" for key in TARGET}
ARMS = ("dbim_tv24", "dbim_tv48", "cie", "chaumet", "dbim_continuation", "cie_paper_schedule")
GROUPS = ("cross_only", "in_pp", "in_tp", "out_pp", "out_tp")
INTERFACE = {"spheres_unit": "spheres", "spheres_common": "spheres", "cylinder_fixed": "cylinder_aligned",
             "cylinder_free": "cylinder_centered"}
LABELS = {"spheres": "Two spheres", "cylinder_centered": "Cylinder, no fixed height",
          "cylinder_aligned": "Cylinder, height +36.75 mm"}
METHODS = {"dbim_tv24":"DBIM–TV 24³", "dbim_tv48":"DBIM–TV 48³", "cie":"FFT–CIE-I",
           "chaumet":"Chaumet–Belkebir CG", "dbim_continuation":"Low-frequency DBIM–LM",
           "cie_paper_schedule":"CIE-I paper schedule", "continuous":"Continuous interface",
           "continuous_exposed":"Continuous interface, extra calibration",
           "continuous_cyclic":"Continuous cylinder, cyclic solve",
           "continuous_initial":"Continuous cylinder, initial dipole basis",
           "two_sphere_challenge":"Fixed two-sphere prior"}


def load_json(path):
    return json.loads(path.read_text())


def raw_key_check(path, design):
    with np.load(design,allow_pickle=False) as query, np.load(path,allow_pickle=False) as prediction:
        wave = prediction["waveform"]
        if (set(prediction.files) != {"keys","waveform"} or not np.array_equal(query["keys"],prediction["keys"])
                or wave.shape != (len(query["keys"]),) or not np.iscomplexobj(wave) or not np.isfinite(wave).all()):
            raise ValueError(f"Prediction does not match the complete geometry request in {path}")


def voxels(path, metadata):
    with np.load(path,allow_pickle=False) as stored:
        cells = stored["epsilon_real"]
    n = metadata["n"]
    if cells.shape != (n,n,n) or not np.isfinite(cells).all():
        raise ValueError(f"Invalid sealed voxel lattice {path}")
    centre = np.array([0.,0.,metadata["center_z_mm"]*1e-3])
    width = metadata["width_m"]

    def sample(points):
        indices = np.floor(n*((points-centre)/width+.5)).astype(int)
        valid = np.all((indices >= 0) & (indices < n),axis=1)
        values = np.ones(len(points))
        values[valid] = cells[tuple(indices[valid].T)]
        return values

    return sample


def geometries(case, candidate, points):
    family = FAMILIES[case]
    output = {}
    rec = candidate(points)
    support = rec >= 1.5
    for label, shape in nominal_references(family,TARGET[case]).items():
        reference = model_at(family,shape,points)
        positive = reference >= 1.5
        delta = rec-reference
        denominator = np.linalg.norm(reference-1)
        info = {"rel_contrast_l2":float(np.linalg.norm(delta)/denominator),
                "interior_rel_l2":float(np.linalg.norm(delta[positive])/denominator),
                "background_rel_l2":float(np.linalg.norm(delta[~positive])/denominator),
                "iou":float(np.count_nonzero(support&positive)/np.count_nonzero(support|positive))}
        keep = len(positive)//4
        down = np.count_nonzero((support&positive)[:keep])/np.count_nonzero((support|positive)[:keep])
        info["sobol_quadrature_iou_change"] = abs(info["iou"]-down)
        output[label] = info
    return output


def cuts(case, sampler):
    points_m = np.linspace(-.080,.080,241)
    u,v = np.meshgrid(points_m,points_m,indexing="xy")
    centre = np.array([0.,0.,0. if case == "spheres" else .03675])
    result = []
    for normal in range(3):
        basis = [j for j in range(3) if j != normal]
        points = np.broadcast_to(centre,(u.size,3)).copy()
        if case == "spheres" and normal == 0:
            points[:,normal] = -.025
        points[:,basis] += np.column_stack((u.ravel(),v.ravel()))
        result.append(sampler(points).reshape(u.shape))
    return np.stack(result)


def collect(args):
    plans = []
    for case in TARGET:
        for arm in ARMS:
            directory = args.voxel/case/arm
            seal = directory/"sealed_receipt.json"
            if seal.is_file():
                rec = load_json(seal)
                if (rec["case"],rec["arm"]) != (case,arm) or "T4" not in rec["device"]:
                    raise ValueError(f"Invalid voxel seal {seal}")
                plans.append((case,arm,directory,rec,directory/"prediction.npz"))
                continue
            process = args.process/f"{case}_{arm}.json"
            if not process.is_file() or load_json(process)["all_expected_seals"]:
                raise FileNotFoundError(f"Expected terminal record {case}/{arm}")
            error = directory/"prediction_failure.json"
            failure = load_json(error) if error.exists() else load_json(process)
            plans.append((case,arm,directory,failure,None))
    for case, matched in INTERFACE.items():
        directory = (args.exposed_interface if case == "spheres_common" else args.interface)/case
        seal = directory/"SEALED.json"
        if seal.exists():
            receipt = load_json(seal)
            if receipt["case"] != case or not receipt["budget_completed"] or "T4" not in receipt["hardware"]:
                raise ValueError(f"Invalid continuous-interface seal {seal}")
            arm = "continuous_exposed" if case == "spheres_common" else "continuous"
            plans.append((matched,arm,directory,receipt,directory/"predictions.npz"))
        else:
            raise FileNotFoundError(f"Expected sealed shared-interface arm {case}")
    for case in ("cylinder_free","cylinder_fixed"):
        directory = args.exposed_interface/case
        seal = load_json(directory/"SEALED.json")
        if seal["case"] != case or not seal["budget_completed"] or "T4" not in seal["hardware"]:
            raise ValueError(f"Wrong initial continuous-interface seal {directory}")
        plans.append((INTERFACE[case],"continuous_initial",directory,seal,directory/"predictions.npz"))
    if args.cyclic:
        for case in ("cylinder_free","cylinder_fixed"):
            directory = args.cyclic/case
            seal = load_json(directory/"SEALED.json")
            if seal["case"] != case or seal.get("cylinder_backend") != "cyclic":
                raise ValueError(f"Wrong cylinder solver seal {directory}")
            plans.append((INTERFACE[case],"continuous_cyclic",directory,seal,directory/"predictions.npz"))
    for case,_,_,_,file in plans:
        if file is not None:
            raw_key_check(file,args.online/f"{TARGET[case]}_predict_keys.npz")
    return plans


def score_campaign(args):
    plans = collect(args)
    args.out.mkdir(parents=True,exist_ok=True)
    sphere_held = args.work/"target-00_offline_held.npz"
    args.work.mkdir(parents=True,exist_ok=True)
    sphere_labels(args.vault,sphere_held)
    points = (qmc.Sobol(d=3,scramble=True,seed=64928).random_base2(20)-.5)*.32
    arrays = {}
    public, rich = [], []
    for case,arm,directory,receipt,prediction in plans:
        material_family = FAMILIES[case]
        refs = nominal_references(material_family,TARGET[case])
        reference_name, reference_shape = next(iter(refs.items()))
        nominal = lambda p: model_at(material_family,reference_shape,p)
        arrays[case+"__nominal"] = cuts(case,nominal)
        row = {"case":LABELS[case],"arm":METHODS[arm],"input":"Official 13-frequency PP", "state":"sealed"}
        if prediction is None:
            row.update(state="solver_or_prediction_failed",stop=str(receipt.get("reason","process did not seal")))
            rich.append({"key":case,"method":arm,"summary":row,"receipt":receipt})
            public.append(row)
            continue
        held = sphere_held if case == "spheres" else args.vault/f"{TARGET[case]}_held.npz"
        design = args.online/f"{TARGET[case]}_predict_keys.npz"
        waves = score(design,prediction,held,"iop_scatter",None)
        for group in waves["groups"]:
            tag = group["group"]
            if group["frequency_MHz"] is None:
                row[tag+"_rel_l2"] = group["rel_l2"]
                row[tag+"_rms"] = group["absolute_complex_rms"]
                row[tag+"_channels"] = group["rows"]
        if arm.startswith("continuous"):
            shape = receipt["shape_SI"]
            def sample(p):
                return model_at(material_family,shape,p)
            stop = "end of staged fit"
            fit_seconds = receipt["actual_fit_wall_s"]
            selected = str(receipt["prediction_level"])
            fit_error = receipt["observation_checks"][selected]["fit_relative_l2"]
            audit_seconds = receipt.get("recorded_forward_audit_wall_s")
            if audit_seconds is None:
                audit_seconds = sum(level["prediction_wall_s"] for level in receipt["observation_checks"].values())
            readout = max(receipt["prediction_and_audit_wall_s"],audit_seconds)
            total = fit_seconds+readout
            maxima = receipt["convergence_by_group"]
        else:
            sample = voxels(directory/"material.npz",receipt)
            stop = receipt["fit_receipt"].get("stop_reason",receipt["fit_receipt"].get("stop"))
            fit_seconds, total = receipt["fit_s"],receipt["total_s"]
            fit_error = receipt["final_training_rel_l2"]
            readout = total-fit_seconds
            maxima = {"original_state_max":max((r["original_vie_residual_max"]
                                                  for r in receipt["prediction_metadata"]),default=0.)}
        geometry = geometries(case,sample,points)
        row.update(calibration=receipt["calibration_id"],fit_rel_l2=fit_error,fit_seconds=fit_seconds,
                   readout_seconds=readout,total_seconds=total,stop=stop,nominal_reference=reference_name,
                   **geometry[reference_name])
        arrays[case+"__"+arm] = cuts(case,sample)
        rich.append({"key":case,"method":arm,"summary":row,"wave_groups":waves,
                     "geometry":geometry,"numerical":maxima,"receipt":receipt})
        if args.fixed and arm=="dbim_tv24":
            folder = args.fixed/case
            fixed = folder/"prediction.npz"
            if (folder/"SEALED.json").is_file():
                fixed_receipt = load_json(folder/"SEALED.json")
                if fixed_receipt["calibration_id"] != receipt["calibration_id"]:
                    raise ValueError("Fixed-material grid transfer changed instrument calibration")
                fix_score = score(design,fixed,held,"iop_scatter",None)
                with np.load(prediction,allow_pickle=False) as a, np.load(fixed,allow_pickle=False) as b:
                    first,second = a["waveform"],b["waveform"]
                    groups = {tag: mask for tag, mask in by_group(a["keys"]).items()}
                    gap = {tag:float(np.linalg.norm((second-first)[take]) / np.linalg.norm(second[take]))
                           for tag,take in groups.items() if np.linalg.norm(second[take])>0}
                rich[-1]["fixed_material_n48"] = {"score":fix_score,"readout":fixed_receipt,"raw_grid_gap":gap}
            elif (folder/"prediction_failure.json").exists():
                rich[-1]["fixed_material_n48"] = load_json(folder/"prediction_failure.json")
            else:
                raise FileNotFoundError(f"Missing fixed 48³ readout attempt for {case}")
        public.append(row)
    snapshot = load_json(PRIOR/"refine/results/scorecard.json")
    for result in snapshot:
        if (result["view"]!="iop_processed" or result["target"] not in ("TwoCubes","CubeSpheres")):
            continue
        base = result["geometry"]["geometry_variants"]["figure"]
        row = {"case":result["target"],"arm":METHODS.get(result["arm"],"Historical DBIM–LM"),
               "state":"historical_seal","input":"Official 13-frequency PP", "calibration":result["calibration_id"],
               "fit_rel_l2":result["fit_rel_l2"],"fit_seconds":result["fit_seconds"],
               "total_seconds":result["total_seconds"],"stop":result["stop_reason"],
               "iou":base["iou_whole_nominal"],"rel_contrast_l2":base["real_contrast_relative_l2"],
               "nominal_reference":"published geometry, archived voxel-volume convention"}
        for g in result["complex_blind"]["groups"]:
            if g["frequency_MHz"] is None:
                tag = g["group"]
                row[tag+"_rel_l2"],row[tag+"_rms"],row[tag+"_channels"] = g["rel_l2"],g["absolute_complex_rms"],g["rows"]
        rich.append({"key":result["target"],"method":result["arm"],"summary":row,"archived":result})
        public.append(row)
    if args.challenge:
        for result in load_json(args.challenge):
            rec = result["receipt"]
            case = {"target-01":"TwoCubes","target-03":"CubeSpheres"}[rec["acquisition_target"]]
            row = {"case":case,"arm":METHODS["two_sphere_challenge"],"input":"Official 13-frequency PP",
                   "state":"sealed_topology_control","calibration":rec["calibration_id"],
                   "fit_seconds":rec["actual_fit_wall_s"],"fit_rel_l2":rec["fit_relative_l2"],
                   "readout_seconds":rec["recorded_forward_audit_wall_s"],
                   "total_seconds":rec["actual_fit_wall_s"]+rec["recorded_forward_audit_wall_s"]}
            label, geo = next(iter(result["geometry"].items()))
            fine = geo.get("20",geo)
            row.update(nominal_reference=label,iou=fine["material_iou"],rel_contrast_l2=fine["contrast_relative_l2"])
            for g in result["held"]["groups"]:
                if g["frequency_MHz"] is None:
                    tag=g["group"]
                    row[tag+"_rel_l2"],row[tag+"_rms"],row[tag+"_channels"] = g["rel_l2"],g["absolute_complex_rms"],g["rows"]
            rich.append({"key":case,"method":"two_sphere_challenge","summary":row,"challenge":result})
            public.append(row)
    np.savez_compressed(args.work/"fresnel_sections.npz",**arrays)
    (args.out/"fresnel_scores.json").write_text(json.dumps(rich,indent=2,allow_nan=False)+"\n")
    fields = list(dict.fromkeys(name for row in public for name in row))
    with (args.out/"table2_fresnel.csv").open("w",newline="") as handle:
        write = csv.DictWriter(handle,fieldnames=fields,lineterminator="\n")
        write.writeheader()
        write.writerows(public)


def main():
    parse = ArgumentParser(description=__doc__)
    parse.add_argument("--online",type=Path,required=True)
    parse.add_argument("--vault",type=Path,required=True)
    collect_root = STORE/"colab"
    parse.add_argument("--voxel",type=Path,default=collect_root/"paper2_unified/fresnel_fits")
    parse.add_argument("--process",type=Path,default=collect_root/"paper2_unified/process_receipts")
    parse.add_argument("--interface",type=Path,default=collect_root/"paper2_interface_v3/interface")
    parse.add_argument("--exposed-interface",type=Path,default=collect_root/"paper2_interface/interface")
    parse.add_argument("--cyclic",type=Path)
    parse.add_argument("--fixed",type=Path)
    parse.add_argument("--challenge",type=Path,help="Offline challenge scorecard, generated after the same holdout seal")
    parse.add_argument("--work",type=Path,default=STORE/"offline_fresnel")
    parse.add_argument("--out",type=Path,default=HERE/"fresnel_results")
    score_campaign(parse.parse_args())


if __name__ == "__main__":
    main()
