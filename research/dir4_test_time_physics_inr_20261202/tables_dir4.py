"""Make reproducible Chinese tables from scored receipts."""
import csv
import json
from pathlib import Path
from statistics import median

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
    lines = ["| 观测 | 方法 | 拟合 | 未见源 | 未见收 | 双未见 | 稳健 χ P99 | 末次已付时间（s） |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for tag,r in rows:
        if not r.get("train"):
            continue
        values = [r["id"],r["method"],*(f(r.get(k,"")) for k in ("train","source","receiver","joint")),
                  f"{float(r['p99']):.3f}",f"{float(r['paid']):.2f}"]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    out = ROOT/"evidence_tables"
    out.mkdir(exist_ok=True)
    for name, method in [("coverage",coverage),("synthetic",synthetic),("measured",measured)]:
        (out/f"{name}.md").write_text(method()+"\n")


if __name__ == "__main__":
    main()
