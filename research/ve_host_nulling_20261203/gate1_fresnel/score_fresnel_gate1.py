"""Score sealed Fresnel predictions at original held physical ports and render material panels."""
from time import perf_counter, process_time
import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from run_fresnel_gate1 import ARMS, BANDS, FOLD_KEYS, HERE, SIDE, Ports, load, norm2, registry

ARM_LABELS = ("DBIM+TV", "Soft-Visible CIE", "Two-stage DBIM", "VE rank 1")


def nominal(specimen):
    axis = (np.arange(SIDE)+.5)*.20/SIDE-.10
    yy,xx = np.meshgrid(axis,axis,indexing="ij")
    foam = xx**2 + yy**2 <= .04**2
    internal = (xx+.005)**2 + yy**2 <= .0155**2
    external = (xx+.0555)**2 + yy**2 <= .0155**2 if "Twin" in specimen else np.zeros_like(foam)
    foam &= ~internal
    air = ~(foam | internal | external)
    regions = dict(foam=foam, internal_plastic=internal, external_plastic=external, air=air)
    reference = .45*foam + 2.*(internal | external)
    return reference,regions


def l2_by_role(prediction, measured, mask):
    return float(np.sqrt(norm2(prediction[mask]-measured[mask])/norm2(measured[mask])))


def score():
    start,cpu = perf_counter(),process_time()
    records,input_checks = [],[]
    figures = HERE/"figures"
    figures.mkdir(exist_ok=True)
    for specimen,fold,ident in registry():
        ref,regions = nominal(specimen)
        ports = [Ports(load(HERE/"online"/f"{ident}__{f}.npz")) for f in BANDS]
        offline = [load(HERE/"offline"/f"{ident}__{f}.npz") for f in BANDS]
        scores_by_arm = {}
        directory = HERE/"predictions"/ident
        for arm in ARMS:
            receipt = json.loads((directory/f"{arm}.json").read_text())
            arrays = load(directory/f"{arm}.npz")
            selected = arrays["selected"]
            stage = [row["label"] for row in receipt["trace"]
                     if row["event"] == "native_accepted_audit" and
                     row["wall_s"] >= receipt["selected_wall_s"] and
                     abs(row["fit"]-receipt["selected_original_train_sse"]) < 1e-12]
            material=selected.reshape(SIDE,SIDE)
            details=dict(specimen=specimen,fold=fold,arm=arm,stop=receipt["stop"],
                         wall_s=receipt["wall_s"],online_cpu_s=receipt["cpu_s"],paid_count=receipt["paid_count"],
                         selected_step=receipt["selected_step"],selected_stage=stage[0] if stage else "recorded",
                         selected_wall_s=receipt["selected_wall_s"],host_fraction=receipt.get("host_fraction"),
                         material_max=float(material.max()))
            for key,region in regions.items():
                details[f"{key}_mean"] = float(material[region].mean()) if region.any() else None
                details[f"{key}_median"] = float(np.median(material[region])) if region.any() else None
            scores_by_arm[arm] = []
            for frequency, port, raw in zip(BANDS,ports,offline,strict=True):
                j,_,_,err = port.forward(selected,incident=raw["B"])
                predicted = raw["S"] @ j
                entry = dict(**details, frequency_GHz=frequency,state_residual=err,
                             train=l2_by_role(predicted,raw["Y"],raw["train_mask"]),
                             **{key:l2_by_role(predicted,raw["Y"],raw[key]) for key in FOLD_KEYS})
                if not all(np.isfinite(entry[key]) for key in ("train",*FOLD_KEYS)) or err > 1e-8:
                    raise ArithmeticError(f"Unqualified offline replay: {ident} {arm} {frequency}GHz")
                records.append(entry)
                scores_by_arm[arm].append(entry)
            replay = np.mean([q["train"]**2 for q in scores_by_arm[arm]])
            np.testing.assert_allclose(replay,receipt["selected_original_train_sse"],rtol=2e-5,atol=1e-9)
        host_a = load(directory/"background_dbim.npz")["host"]
        host_b = load(directory/"ve.npz")["host"]
        np.testing.assert_array_equal(host_a,host_b)
        input_checks.append(dict(observation=ident, identical_stage1_host=True, native_audit_replayed=4))
        draw(ident,fold,directory,figures,ref,scores_by_arm)
    with (HERE/"held_port_scores.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summary={}
    for specimen,_,_ in registry():
        if specimen in summary:
            continue
        summary[specimen]={}
        for arm in ARMS:
            conditions=[r for r in records if r["specimen"]==specimen and r["arm"]==arm]
            summary[specimen][arm]={key:float(np.mean([r[key] for r in conditions])) for key in ("train",*FOLD_KEYS)}
            summary[specimen][arm]["wall_s"]=float(np.mean([r["wall_s"] for r in conditions]))
    (HERE/"score_receipt.json").write_text(json.dumps(dict(rows=len(records),checks=input_checks,averages=summary,
                                                          scoring_wall_s=perf_counter()-start,
                                                          scoring_cpu_s=process_time()-cpu),indent=2)+"\n")


def draw(ident,fold,directory,figures,reference,metrics):
    fig,axes=plt.subplots(1,5,figsize=(13.6,3.05),layout="constrained")
    images=[reference]+[load(directory/f"{arm}.npz")["selected"].reshape(SIDE,SIDE) for arm in ARMS]
    panel_titles=["Nominal geometry"]+list(ARM_LABELS)
    for ax,image,title in zip(axes,images,panel_titles,strict=True):
        im=ax.imshow(image,extent=(-100,100,-100,100),origin="lower",vmin=0,vmax=3,
                     interpolation="nearest",cmap="viridis")
        ax.set_title(title,fontsize=10)
        ax.set_xticks((-75,0,75))
        ax.set_yticks((-75,0,75))
        ax.set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")
    for ax,arm in zip(axes[1:],ARMS,strict=True):
        e=[r["double"] for r in metrics[arm]]
        ax.set_xlabel(f"x (mm)   ·   double holdout {e[0]:.3f} / {e[1]:.3f}",fontsize=8)
    fig.colorbar(im,ax=axes,shrink=.76,label=r"Contrast $\chi=\epsilon_r-1$")
    fig.suptitle(f"{ident.split('__')[0]} · split {fold} · shared 2 + 4 GHz model")
    fig.savefig(figures/f"{ident}.png",dpi=160)
    for ax in axes:
        ax.images[0].set_clim(0,20)
    fig.savefig(figures/f"{ident}__full_scale.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        score()
