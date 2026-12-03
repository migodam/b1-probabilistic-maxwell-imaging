"""Register the derived observations and the CIE feedback experiment."""
import argparse
import csv
from pathlib import Path


TOPIC = "laplacian_som_decisive_20261203"
DATASET = "laplacian_som_control_20261203"
DIRECTORY = "research/" + TOPIC
REPORT = f"https://migodam.github.io/b1-probabilistic-maxwell-imaging/{DIRECTORY}/"
RELEASE = "https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/laplacian-som-decisive-20261203"


def extend(path, rows):
    with path.open(newline="") as stream:
        existing = {tuple(row[:3]) for row in csv.reader(stream)}
    with path.open("a", newline="") as stream:
        output = csv.writer(stream, lineterminator="\n")
        for row in rows:
            if tuple(row[:3]) not in existing:
                output.writerow(row)


def append_once(path, marker, content):
    old = path.read_text()
    if marker not in old:
        path.write_text(old.rstrip() + "\n\n" + marker + "\n\n" + content + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handbook", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.observations.glob("*.npz"))
    if len(files) != 16:
        raise RuntimeError(f"expected sixteen frozen control observations, found {len(files)}")
    summary = [DATASET, "父研究 TM 六件队列中的已暴露 Austria 和闭壳",
               "二维标量 TM 离线机制", "2 件继承几何，16 条派生配对视图",
               "8 条同一 96² 净复场的 24²/32² 与 0%/2% 读数；8 条 24² 圆盘同网格闭壳 χ=1/3/5/10 两孔径 2% 控制。",
               "NPZ 在本轮核心包的 results/observations 和项目外置盘。", "Y、n、k、尺寸、角度、接收坐标与 σ",
               "只作固定材料离线机制，不进入在线 12 观测排名。", DIRECTORY, DIRECTORY,
               "FREEZE_ZH.md", "phase1/mechanism.py", RELEASE]
    extend(args.handbook / "COHORTS.csv", [summary])
    observations = []
    for file in files:
        parts = file.stem.split("__")
        version = "archived-clean-96-square" if parts[-1] == "peakNone" else "controlled-amplitude-disk24"
        observations.append([DATASET, parts[0], file.stem, version, "results/observations/" + file.name,
                             "父对象和同复高斯方向来自 tm_scattering_pathology_20261202 / " + "__".join(parts[:2])])
    extend(args.handbook / "OBSERVATIONS.csv", observations)
    entry = ["laplacian_som_full_ls", "WeightedQR/FullLS、online.exact_current/finite_current", "Mac CPU FP64",
             "同锁亮电流的逐源完整残差 CIE、精确变量投影及有限粗细回流",
             "同一步比 D/D*，同候选比较已付 CPU/墙钟。独立留出另计。",
             DIRECTORY + "/phase1/linear.py", DIRECTORY + "/phase1/linear.py"]
    extend(args.handbook / "OPERATORS.csv", [entry])
    append_once(args.handbook / "DATASETS_ZH.md", "<!-- LAPLACIAN_SOM_20261203 -->",
        "## Laplacian SOM 固定材料控制\n\n"
        "两件历史几何构成 16 条离线派生读数。24²/32²、0%/2%、闭壳真峰与孔径均在物体内配对。在线四臂读取父研究原有 12 份名义 10% 观测。"
        f" [本轮合同与数组]({REPORT}reproduce.html)")
    append_once(args.handbook / "OPERATORS_ZH.md", "<!-- LAPLACIAN_SOM_20261203 -->",
        "## 逐源完整残差的 SOM 剖面\n\n"
        "共同状态 QR 配逐源接收低秩修正，保留原 CIE 状态 β 乘子及观测硬锁。有限粗细回流与全暗 CGLS 各支付 8 次 D/D*。"
        f" [方法与结果]({REPORT})")


if __name__ == "__main__":
    main()
