"""Register the new cohort and operators in the existing research site."""
import argparse
import csv
from itertools import product
from pathlib import Path

from contract import SNRS, TARGETS

STUDY = "port_maxwell_highres_3d_benchmark_20261211"
ID = "pm_highres3d_20261211"
GPU_ID = "pm_highres3d_mps16_20261211"
PATH = f"research/{STUDY}"
RELEASE = "https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highres-3d-20261211"


def append_rows(path, rows):
    previous = {tuple(row) for row in csv.reader(path.open())}
    rows = [row for row in rows if tuple(row) not in previous]
    if rows:
        with path.open("a", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerows(rows)


def append_note(path, title, text):
    mark = "<!-- PM_HIGHRES_3D_20261211 -->"
    with path.open("r+") as handle:
        content = handle.read()
        if mark not in content:
            handle.write(f"\n{mark}\n\n## {title}\n\n{text}\n")


def register(worktree):
    handbook = worktree / "research" / "experiment_handbook"
    append_rows(handbook / "COHORTS.csv", [(
        ID, "本轮解析体模、独立细网三分量正演", "三维仿真", "6 件独立材料，3 个配对 SNR",
        "12³ 胞心反演、24³ 立方脉冲 Galerkin 参考；四频、16 个端口、4 个活动端、24 个三态码；每频 12 秒",
        "报告、公开复算包", "legal/*.npz，已知空场、名义负载、四频原始复波及实分量热噪标准差",
        "同一材料合同的五臂比较和封存后 H1/H2 评分", PATH, PATH, "FREEZE_ZH.md",
        "vault/*.npz；seal.py 后接 score.py", RELEASE,
    ), (
        GPU_ID, "同六件连续几何、32³ 独立 Galerkin 参考", "三维仿真", "同六件独立材料，70 dB 网格配对",
        "16³ 胞心反演、32³ 参考；同一阵列、码、频率和采集时间",
        "报告、公开 GPU 复算包", "GPU 复算包 legal/*.npz，70 dB 训练波及名义端接",
        "六件五臂的细格复测，独立生成参考波", PATH, PATH, "FREEZE_ZH.md",
        "GPU 复算包 vault/*.npz，经独立封存", RELEASE,
    )])
    kinds = {"coded": "24 码切换共用", "fixed": "4 口匹配负载", "ideal": "理想全 16 口"}
    observation_rows = [
        (ID, name, f"{ID}_{name}_{snr}_{kind}", "four-frequency-train",
         f"legal/{name}.npz#{kind}_{snr}", f"{kinds[kind]}；目标独立，SNR 配对")
        for name, snr, kind in product(TARGETS, SNRS, kinds)]
    observation_rows += [
        (ID, name, f"{ID}_{name}_{snr}_{held}", "sealed-holdout",
         f"vault/{name}.npz#{held}_{snr}", "H1 开路新接收端；H2 4.6 GHz" )
        for name, snr, held in product(TARGETS, SNRS, ("h1", "h2"))]
    observation_rows += [
        (GPU_ID, name, f"{GPU_ID}_{name}_70_{kind}", "32³-reference-four-frequency",
         f"{'vault' if kind in ('h1','h2') else 'legal'}/{name}.npz#{kind}_70",
         "GPU 复算包，70 dB 同体模网格配对")
        for name, kind in product(TARGETS, (*kinds, "h1", "h2"))]
    append_rows(handbook / "OBSERVATIONS.csv", observation_rows)
    append_rows(handbook / "OPERATORS.csv", [
        ("pm_highres3d_dyadic_20261211", "Fixture.evaluate / MPSFixture", "Apple M4 CPU / Metal GPU",
         "同一开路矢量 FFT-VIE 服务多右端、固定匹配端选四列、互易切线和独立开路探头",
         "所有试步、批量 FFT/原状态右端、留出正演和装配摊销",
         f"{PATH}/physics.py", f"{PATH}/physics.py"),
        ("pm_highres3d_vvna_20261211", "fit_stage, MaterialObjective", "Apple M4 CPU",
         "四频装载原波、无源互易 Cayley、物理 S 方向 Fisher 传递、逐频与逐对象留一",
         "24 个删码重拟合、分摊 CV、逐频网络代价、全波材料求解和终点复验",
         f"{PATH}/reconstruct.py", f"{PATH}/reconstruct.py"),
    ])
    links = f"[三维报告](../{STUDY}/index.html) · [数据与复算](../{STUDY}/handoff.html)"
    append_note(handbook / "README.md", "多频 16 端口三维高分辨率比较",
                f"`{ID}` 用六件独立材料比较固定四口、两条 Virtual VNA、原波直接法和理想全阵。{links}")
    append_note(handbook / "OPERATORS_ZH.md", "开路共享三维矢量态和网络 Fisher",
                "新算子保存 24³→12³ 与 32³→16³ 独立参考和反演、原 VIE 残差、带载网络及两个未拟合复波。"
                f"逐频网络拟合、材料迭代及留出复验分账。{links}")
    append_note(handbook / "BASELINES_AND_ERRATA_ZH.md", "原 Figure 10、11 的单频网格范围",
                "原单频 6³ 对照来自不同阵列、材料和数据。新四频结果另外登记，给出精确的体积"
                f"表示上限和逐体素 IoU 敏感度。{links}")
    index = worktree / "research" / "index.html"
    src = index.read_text()
    marker = "<!-- PM_HIGHRES_3D_20261211 -->"
    if marker not in src:
        card = (
            marker + '<section class="card"><h2>三维多频 Port–Maxwell 与 Virtual VNA</h2>'
            '<p>六件体模、两种独立细网及留出端口和频率，逐件比较两种方法。'
            f'</p><p><a href="{STUDY}/">查看实验结果</a> · '
            f'<a href="{STUDY}/handoff.html">数据与复算</a></p></section>')
        anchor = src.find("<!-- PORT_MAXWELL_VVNA_STRONG_CONTROLS_20261210 -->")
        if anchor < 0:
            raise ValueError("could not locate the Port–Maxwell study list")
        index.write_text(src[:anchor] + card + src[anchor:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worktree", type=Path)
    register(parser.parse_args().worktree)
