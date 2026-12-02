"""Make reproducible Chinese tables from scored receipts."""
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent


def f(value):
    return "—" if value in (None, "") else f"{100.*float(value):.2f}%"


def read_rows(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def terminal(rows):
    best = {}
    for row in rows:
        key = row["id"], row["method"]
        prefix = float(row["prefix"])
        if key not in best or prefix > float(best[key]["prefix"]):
            best[key] = row
    return list(best.values())


def coverage():
    planned = {"base": (5,5), "austria": (1,6), "part1": (20,60),
               "topology": (24,576), "fresnel": (5,22)}
    names = {"base": "五件连续标本", "austria": "Austria", "part1": "Part 1 独立强散射",
             "topology": "阵列与噪声", "fresnel": "Fresnel 2001／2005"}
    pilot_tags = ("engineering_pilot", "mac_ablation32", "mac_grid48", "mac_resonance_topology",
                   "mac_fresnel2001_240s", "mac_fresnel2005_90s", "measured_controls_pilot",
                   "mac_fresnel2001_first_subset")
    covered = {lane: set() for lane in planned}
    lines = ["| 队列 | 独立对象／条件（登记） | 已计分条件 | RTX 已封存 |",
             "|---|---:|---:|---:|"]
    for tag in pilot_tags:
        for row in terminal(read_rows(ROOT/"score"/tag/"scores.csv")):
            if row["train"]:
                key = row["id"].split("__n")[0] if row["lane"] == "base" else row["id"]
                covered[row["lane"]].add(key)
    for lane, (units, views) in planned.items():
        path = ROOT/"dispatch"/lane/"seal.json"
        actual = len({r["id"] for r in json.loads(path.read_text())["pairs"]}) if path.is_file() else 0
        lines.append(f"| {names[lane]} | {units}／{views} | {len(covered[lane])} | {actual} |")
    return "\n".join(lines)


def synthetic():
    directory = ROOT/"score/mac_ablation32"
    lines = []
    path = directory/"paired.json"
    if not path.is_file():
        return "32² 配对计分尚在执行。"
    rows = json.loads(path.read_text())
    for lane, label in (("base","五件连续标本"),("austria","Austria 六条件")):
        lines += [f"### {label}", "", "| 对照 | 物理量 | 差值 RFF－对照 | 95% 区间 | 胜／平／负 |",
                  "|---|---|---:|---:|---:|"]
        for method in ("dbim_tv","soft_cie","pixel_tv","rff_fixed","rff_q3","rff_matched",
                       "fourier_matched","siren","levelset","adam","gn"):
            for metric in ("material", "inside", "background", "joint") if method in ("dbim_tv","soft_cie") else ("material","joint"):
                r = next((i for i in rows if (i["lane"],i["prefix"],i["comparison"],i["metric"])
                          == (lane,15.,method,metric)), None)
                if r is None:
                    continue
                display = f if metric != "background" else lambda x: f"{x:+.4f} χ"
                interval = "—" if r["ci95"] is None else f"[{display(r['ci95'][0])}, {display(r['ci95'][1])}]"
                lines += [f"| {method} | {metric} | {display(r['mean'])} | {interval} | {r['wins']}／{r['ties']}／{r['losses']} |"]
        lines += [""]
    table = terminal(read_rows(directory/"scores.csv"))
    logs = {}
    for row in table:
        if row["lane"] != "base":
            continue
        logs.setdefault(row["method"],[]).append(row)
    lines += ["### 实付候选与耗时", "", "| 方法 | 五件末档原候选审计中位数 | 运行墙钟中位数（s） |",
              "|---|---:|---:|"]
    for method, vals in sorted(logs.items()):
        lines += [f"| {method} | {median([int(v['audits']) for v in vals]):g} | {median([float(v['arm_wall']) for v in vals]):.2f} |"]
    return "\n".join(lines)


def measured():
    first = "mac_fresnel2001_240s" if (ROOT/"score/mac_fresnel2001_240s/scores.csv").exists() else "mac_fresnel2001_first_subset"
    tags = (first, "mac_fresnel2005_90s")
    rows = [(tag,r) for tag in tags for r in terminal(read_rows(ROOT/"score"/tag/"scores.csv"))]
    if not rows:
        return "暗室队列尚在拟合。工程夹具的首例 Soft-CIE 已完成 900 步。"
    lines = ["| 观测 | 方法 | 拟合 | 未见源 | 未见收 | 双未见 | 稳健 χ P99 | 入选候选墙钟（s） |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for tag,r in rows:
        if not r.get("train"):
            continue
        values = [r["id"],r["method"],*(f(r.get(k,"")) for k in ("train","source","receiver","joint")),
                  f"{float(r['p99']):.3f}",f"{float(r['paid']):.2f}"]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def contrast_table(rows, control, metrics, *, subgroup=None):
    """Compare resolved pairs by independent material/configuration."""
    if not rows:
        return ["本组结果尚待封存。"]
    ids = {r["id"] for r in rows}
    rff = {r["id"]: r for r in rows if r["method"] == "rff"}
    refs = {r["id"]: r for r in rows if r["method"] == control}
    blocks = {}
    for ident in sorted(ids):
        if ident not in rff or ident not in refs:
            continue
        left, right = rff[ident], refs[ident]
        name = "全组" if subgroup is None else subgroup(left)
        for metric in metrics:
            if not left.get(metric) or not right.get(metric):
                continue
            groups = blocks.setdefault((name, metric), {})
            groups.setdefault(left["unit"], []).append(float(left[metric])-float(right[metric]))
    if not blocks:
        return ["本组暂无可用配对。"]
    rng = np.random.default_rng(2026120234)
    out = ["| 条件 | 指标 | 对象／配对 | RFF－对照 | 95% 区间 | 胜／负 |",
           "|---|---|---:|---:|---:|---:|"]
    for (name, metric), groups in sorted(blocks.items()):
        by_object = np.array([np.mean(g) for g in groups.values()])
        values = np.concatenate([np.array(g) for g in groups.values()])
        display = f if metric != "background" else lambda x: f"{x:+.4f} χ"
        if len(by_object) < 2:
            interval = "—"
        else:
            lo, hi = np.quantile(rng.choice(by_object,size=(10000,len(by_object)),replace=True).mean(1), [.025,.975])
            interval = f"[{display(lo)}, {display(hi)}]"
        out.append(f"| {name} | {metric} | {len(by_object)}／{len(values)} | {display(by_object.mean())} | {interval} | "
                   f"{int((values<0.).sum())}／{int((values>0.).sum())} |")
    return out


def resonance_topology():
    measured = terminal(read_rows(ROOT/"score/mac_resonance_topology/scores.csv"))
    if not measured:
        return "Mac 队列已按固定编号选取 2 件 Part 1 和 1 件 SRAP，等待评分。"
    out = ["Mac 12 秒配对统计。表中相减的相对误差以百分点理解，背景用材料对比度单位。",
           "需要至少两个独立对象才能显示重采样区间。", ""]
    for lane,label in (("part1","Part 1 两件"),("topology","SRAP 首件")):
        selected = [r for r in measured if r["lane"] == lane]
        out += [f"## {label}", ""]
        for control in ("dbim_tv","soft_cie"):
            out += [f"### 对照 {control}", ""]
            out += contrast_table(selected,control,("material","inside","background","independent"))
            out += [""]
            if lane == "topology":
                subgroup = lambda r: r["condition"] + " @ " + f(float(r["nominal_noise"]))
                out += contrast_table(selected,control,("material","independent"),subgroup=subgroup)
                out += [""]
    return "\n".join(out)


def measured_costs():
    first = "mac_fresnel2001_240s" if (ROOT/"runs/mac_fresnel2001_240s/seal.json").exists() else "mac_fresnel2001_first_subset"
    tags = (first, "mac_fresnel2005_90s")
    lines = ["| 批次 | 观测 | 方法 | 实际更新／计划 | 原频合格审计 | 实付墙钟 s | 停因 |",
             "|---|---|---|---:|---:|---:|---|"]
    for tag in (*tags, "mac_fresnel2001_native900"):
        panel = ROOT/"runs"/tag
        seal = panel/"seal.json"
        if not seal.is_file():
            continue
        for item in json.loads(seal.read_text())["pairs"]:
            r = json.loads((panel/"lanes"/item["id"]/(item["method"]+".json")).read_text())
            if "updates" in r["stats"]:
                updates = r["stats"]["updates"]
            elif r["stats"].get("stages"):
                updates = sum(stage["outer"] for stage in r["stats"]["stages"])
            elif r["method"] in ("dbim", "dbim_tv", "soft_cie_900") and r["rows"]:
                updates = "≥" + str(max(row.get("update",0) for row in r["rows"]))
            else:
                updates = "—"
            stop = str(r["stats"].get("stop_reason",r["stop"])).replace("|","/")
            lines.append(f"| {tag} | {item['id']} | {item['method']} | {updates}／{r['max_steps']} | "
                         f"{r['qualified']} | {r['wall']:.2f} | {stop} |")
    return "\n".join(lines)


def measured_pairs():
    first = "mac_fresnel2001_240s" if (ROOT/"score/mac_fresnel2001_240s/scores.csv").exists() else "mac_fresnel2001_first_subset"
    out = []
    for panel in (first, "mac_fresnel2005_90s", "mac_fresnel2001_native900"):
        chosen = terminal(read_rows(ROOT/"score"/panel/"scores.csv"))
        if not chosen:
            continue
        out += [f"## {panel}", ""]
        for control in ("dbim_tv","dbim","soft_cie_900"):
            out += [f"### 对照 {control}", ""]
            out += contrast_table(chosen,control,("source","receiver","joint"))
            out += [""]
    return "\n".join(out)

def main():
    out = ROOT/"evidence_tables"
    out.mkdir(exist_ok=True)
    for name, method in [("coverage",coverage),("synthetic",synthetic),("measured",measured),
                         ("resonance_topology",resonance_topology),("measured_costs",measured_costs),
                         ("measured_pairs",measured_pairs)]:
        (out/f"{name}.md").write_text(method().rstrip()+"\n")


if __name__ == "__main__":
    main()
