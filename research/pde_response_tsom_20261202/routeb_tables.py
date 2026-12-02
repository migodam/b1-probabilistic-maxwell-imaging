"""Build auditable Route B tables from completed receipts and sealed scores."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
SEEDS = ("low","annulus","residual","residual_full")
SCOPES = ("austria","part1","historical","fresnel")
PROJ_METRICS = ("relative_current","relative_field","relative_state","relative_cie_state",
                "material_total_nrmse","material_interior_nrmse","iou")


def rows(path):
    if not path.is_file():
        return []
    with open(path,encoding="utf-8",newline="") as handle:
        return list(csv.DictReader(handle))


def markdown(headers, records):
    def get(x):
        return f"{x:.4g}" if isinstance(x,float) else (str(x) if x not in (None,"") else "—")
    flat = ["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|"]
    flat.extend("| "+" | ".join(get(x) for x in row)+" |" for row in records)
    return "\n".join(flat)


def export_csv(file_path, data):
    if not data:
        return
    fields = list(dict.fromkeys(key for entry in data for key in entry))
    with file_path.open("w",encoding="utf-8",newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def off_rows(folder):
    for file in sorted((HERE/"development"/folder).glob("*.json")):
        entry = json.loads(file.read_text())
        yield file,entry


def data_ratios():
    out = []
    for seed in SEEDS:
        for _, entry in off_rows("layer2_"+seed):
            paired = defaultdict(dict)
            case = entry["case"]
            obj = "Austria" if case.startswith("austria") else case.split("__")[0]
            for row in entry["rows"]:
                key = tuple(row[x] for x in ("reference","rank","protected","soft","projection"))
                paired[key][row["arm"]] = row
            for key, family in paired.items():
                base = family["fourier"]
                for arm,row in family.items():
                    if arm=="fourier":
                        continue
                    ratio = {met:(row[met]/base[met] if base[met] else None) for met in PROJ_METRICS}
                    ratio["ordinary_readout_ratio"] = row["ordinary_readout_total"]/base["ordinary_readout_total"]
                    out.append(dict(case=case, object=obj, seed=seed, reference=key[0], rank=key[1],
                                    protected=key[2], soft=key[3], projection=key[4], arm=arm, **ratio,
                                    IoU_change=row["iou"]-base["iou"]))
    return out


def paired_mechanism_summary(table):
    by = defaultdict(lambda: defaultdict(list))
    for row in table:
        if (row["rank"],row["protected"],row["projection"])!=(48,24,"state_weighted"):
            continue
        key = (row["seed"], row["reference"], "Soft" if row["soft"] else "Hard", row["arm"])
        by[key][row["object"]].append(row)
    out=[]
    for key, objects in by.items():
        r = []
        for met in PROJ_METRICS[:-1]+("IoU_change",):
            r.append(median(mean(x[met] for x in arr) for arr in objects.values()))
        out.append(dict(seed=key[0], reference=key[1], channel=key[2], arm=key[3], objects=len(objects),
                        **dict(zip(PROJ_METRICS[:-1]+("IoU_change",),r))))
    return out


def compile_tables():
    op = [(file.stem,r["reference"],r["arm"],r["gamma_times_L"],r["seed_defect"],r["response_error"],
           r.get("drift_state"),r.get("drift_green"),r["adjoint_error"])
          for file,v in off_rows("layer1") for r in v["rows"]]
    ratios = data_ratios()
    export_csv(HERE/"LAYER2_MATCHED_RATIOS.csv",ratios)
    ranked = paired_mechanism_summary(ratios)
    export_csv(HERE/"LAYER2_OBJECT_SUMMARY.csv",ranked)
    tq=[]
    for _,probe in off_rows("tq_weighted_identity"):
        base=probe["rows"][0]
        for arm in probe["rows"][1:]:
            tq.append(dict(case=probe["case"],arm=arm["arm"],added_rank=arm["added_rank"],
                           ratio_state=arm["relative_cie_state"]/base["relative_cie_state"],
                           ratio_field=arm["relative_field"]/base["relative_field"],
                           ratio_material=arm["material_total_nrmse"]/base["material_total_nrmse"],
                           ratio_interior=arm["material_interior_nrmse"]/base["material_interior_nrmse"],
                           iou_change=arm["iou"]-base["iou"]))
    export_csv(HERE/"TQ_PROPAGATION_ABLATION.csv",tq)
    table = ["# 路线 B 实验大表","",
             "材料和场误差越低越好。带真值的算子与空间表仅用于开发诊断。单频在线选择只用当时已完成的无损盘元正演训练目标。",
             "", "## 表 1　实际低频种子的算子缺陷", "",
             markdown(("观测","参考","算子","γL","原 VIE 缺陷","相对响应误差","材料项","Green 项","伴随误差"),op),
             "", "## 表 2　同秩空间误差比", "",
             "保护 24 个 Fourier 方向，总暗秩 48。各臂共同仿射锚。先在同一独立材料内求平均，再对材料取中位数。IoU 报绝对差。分母为各自的同秩 Fourier。",
             "",markdown(("种子","参考","空间","响应","物体数","电流","场","状态","加权状态","材料全图","目标内部","IoU 差"),
                         [(r["seed"],r["reference"],r["channel"],r["arm"],r["objects"],
                           *[r[k] for k in PROJ_METRICS[:-1]],r["IoU_change"])
                          for r in ranked if r["arm"] in ("exact","pde9","TQ") and r["reference"] in ("early","oracle")]),
             "", "逐条件、秩、投影和无传播臂见 [原表](LAYER2_MATCHED_RATIOS.csv) 与 [物体层表](LAYER2_OBJECT_SUMMARY.csv)。", ""]
    powers = []
    for file,value in off_rows("full_schur"):
        powers.extend((file.stem,r["key"],r["full_real_dimension"],r["active_rank"],r["min"],r["median"],r["max"])
                      for r in value["rows"])
    if powers:
        table.extend(["## 表 3　同点完整实材料 Schur 谱","",
                      markdown(("观测","空间","材料维数","数值秩","最小","中位","最大"),powers),""])
    table.extend(["## 表 4　小中网格逐臂终点","",
                  "已完成且资格合格的同机在线路线。离线独立重解及评分另计。全图 L2 为观测中位数。分组置信区间在随后的主比较里按独立物体配对。",""])
    online, paired, status = [], [], []
    for queue in SCOPES:
        score = HERE/"scoring"/queue
        advances = rows(score/"selected_metrics.csv")
        if not advances:
            status.append((queue,"未封存","—"))
            continue
        summary = json.loads((score/"summary.json").read_text())
        status.append((queue,summary["selected_replay_slots"],str(summary["candidate_status"])))
        counts=defaultdict(list)
        for r in advances:
            if r["criterion"]=="full_paid" and r["comparison"]=="all" and r["status"]=="verified":
                counts[r["arm"]].append(r)
        for arm, cases in counts.items():
            def mid(key):
                data=[float(c[key]) for c in cases if c.get(key)]
                return median(data) if data else None
            paid=[json.loads((HERE/"online"/c["observation_id"]/(arm+".json")).read_text()) for c in cases]
            online.append((queue,arm,len(cases),len(set(c["object_id"] for c in cases)),mid("rel_l2"),mid("int_l2"),
                           mid("iou"),sum(c.get("high_quality")=="True" for c in cases),
                           sum(float(c["rel_l2"])>1.5 for c in cases if c.get("rel_l2")),
                           mid("train_rel"),mid("held_source_rel"),mid("held_receiver_rel"),mid("selected_wall_s"),
                           median(p["end_to_end_wall_s"] for p in paid),
                           median(p["FFT_2D"] for p in paid),median(p["LU"] for p in paid)))
        for r in rows(score/"paired_summary.csv"):
            if (r["comparison"] not in ("pde_hard:fourier_hard","pde_soft:fourier_soft") or
                r["criterion"] not in ("common_wall","common_updates") or
                r["metric"] not in ("rel_l2","int_l2","iou","held_source_rel","held_receiver_rel","train_res")
                    or r["mean_delta"]==""):
                continue
            paired.append((r["queue"],r["criterion"],r["scope"],r["comparison"],r["metric"],
                           int(r["observations"]),int(r["objects"]),float(r["mean_delta"]),
                           float(r["CI95_low"]) if r["CI95_low"] else None,float(r["CI95_high"]) if r["CI95_high"] else None))
    table.extend([markdown(("队列","方法","合格观测","实物／材料","全图 L2","内部 L2","IoU","HQ","L2>1.5","训练残差","留源","留收",
                            "选点实付 s","整路线实付 s","FFT 中位数","LU 中位数"),online),
                  "", "## 表 5　两种严格共同前缀与物体 Bootstrap", "",
                  markdown(("队列","共同前缀","比较口径","配对","指标","观测","物体","PDE−Fourier","95% 下限","95% 上限"),paired),
                  "", "## 表 6　独立双精度计分覆盖", "",
                  markdown(("队列","计分槽位","资格"),status),""])
    (HERE/"ROUTE_B_TABLES_ZH.md").write_text("\n".join(table)+"\n",encoding="utf-8")
    telemetry()


def telemetry():
    all_cost = []
    for folder in ("online","development/online","development/rolling_control"):
        for f in sorted((HERE/folder).glob("*/*.json")):
            if f.name.endswith(".error.json"):
                continue
            a = json.loads(f.read_text())
            if "end_to_end_wall_s" not in a:
                continue
            s = a["counts"]
            stages=[r for r in a.get("stages",[]) if "basis_storage_bytes" in r]
            all_cost.append(dict(
                phase=folder,case=f.parent.name,arm=f.stem, side=a["operator_side"], device=a["device"],
                update=a["updates"],first_crossed_gate=sum(x.get("first_gate_step") is not None for x in a.get("stages",[])),
                end_to_end_wall_s=a["end_to_end_wall_s"], CPU_s=a.get("end_to_end_CPU_s",a.get("CPU_s")),
                serialized_output_wall_s=a["array_output_wall_s"],
                wall_s_including_saved_arrays=a["end_to_end_wall_s"]+a["array_output_wall_s"],
                input_wall_s=a["observation_load_s"],orig_audit_wall_s=sum(r["audit_wall_s"] for r in a["audits"]),
                original_audits=len(a["audits"]),qualified=sum(r["qualified"] for r in a["audits"]),
                fft2=a["FFT_2D"],lu_total=a["LU"],sparse_lu=s.get("sparse_LU",0),
                adjoint_triangular_RHS=s.get("sparse_LU_adjoint_RHS",0),
                forward_triangular_RHS=s.get("sparse_LU_forward_RHS",0),
                basis_bytes_max=max((r["basis_storage_bytes"] for r in stages),default=None),
                factor_bytes_max=max((r["factor_storage_bytes"] or 0 for r in stages),default=None),
                torch_device_interval_s=a.get("device_interval_s"),torch_gpu_peak_bytes=a.get("gpu_peak_bytes"),
                **{k:v for k,v in s.items() if k.endswith("_seconds") or k.startswith(("basis_","fourier_","receiver_", "A_gram"))}))
    for folder in ("layer1","angles","full_schur",*[f"layer2_{seed}" for seed in SEEDS],
                   "layer2_protected_residual","layer2_protected_residual_full","tq_weighted_identity"):
        for _,value in off_rows(folder):
            c=value.get("counters",value.get("counts",{}))
            original_lu=c.get("dense_original_LU_count",0)
            auxiliary_lu=c.get("sparse_LU",0)+c.get("auxiliary_green_LU_count",0)
            all_cost.append(dict(phase="development/"+folder,case=value["case"],arm="joint_offline_probe",
                                 device="cpu",end_to_end_wall_s=value.get("paid_wall_s",value.get("wall_s")),
                                 CPU_s=value.get("paid_cpu_s"),fft2=c.get("original_green_2D_transforms",0),
                                 lu_total=original_lu+auxiliary_lu,sparse_lu=auxiliary_lu,
                                 dense_lu=original_lu,
                                 forward_triangular_RHS=c.get("sparse_LU_forward_RHS",0),
                                 adjoint_triangular_RHS=c.get("sparse_LU_adjoint_RHS",0),
                                 **c))
    for f in sorted((HERE/"development/multiband").rglob("*.json")):
        p=json.loads(f.read_text())
        if "stages" not in p:
            continue
        all_cost.append(dict(phase="development/multiband",case=p["observation"],arm=p["method"],
                             side=p["side"],device=p["device"],end_to_end_wall_s=p["run_wall_seconds"],
                             CPU_s=p["run_cpu_seconds"],serialized_output_wall_s=p["array_output_wall_s"],
                             inherited_paid_1lambda_wall_s=p["shared_prefix_wall_seconds"],
                             per_freq_and_original_engine_ledger=str(f.relative_to(HERE))))
    export_csv(HERE/"COST_LEDGER.csv",all_cost)


if __name__=="__main__":
    compile_tables()
