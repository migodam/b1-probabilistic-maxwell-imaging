"""Write this study's additive experiment-handbook records."""
import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent
STUDY = "research/d_cie_flux_inversion_20261201"
URL = f"https://migodam.github.io/b1-probabilistic-maxwell-imaging/{STUDY}/"
COHORT = "d_cie_flux_te16"
RELEASE = "https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/d-cie-flux-inversion-20261201"


def write_table(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def main():
    registry = HERE / "registry"
    registry.mkdir(exist_ok=True)
    write_table(registry / "COHORTS.csv",
                "dataset,origin,kind,population,contract,access,online_fields,role,"
                "workspace_dir,repo_dir,reference,offline_scoring,source",
                [[COHORT, "Sol 与 Inv_SLAM 2026-12-01 解析几何及独立守恒 H_z 有限体积",
                  "2D TE 全矢量跨网格合成", "16 件独立材料，四族各四件",
                  "2λ 方域，113→12 点/真空波长，εr [1,8]，满环/半环×5/10/20% 复噪声，共 96 视图",
                  RELEASE, "obs,theta,rx_xy,rx_pol,tx_idx,rx_idx,n,side,k,eps_min,eps_max,noise_level",
                  "新合成材料。在线仅拟合观测，未见源与未见接收的复场、材料、腔标签供独立评分",
                  STUDY, STUDY, "REPORT_ZH.md", "score_offline.py", URL]])
    with (HERE / "data/observations.csv").open(newline="") as stream:
        ledger = list(csv.DictReader(stream))
    write_table(
        registry / "OBSERVATIONS.csv", "dataset,object_id,observation_id,version,path,parent_or_note",
        [[COHORT, row["object_id"], row["case_id"], "TE_Hz_FVM_PML113_to_VIE24",
          f"{STUDY}/data/{row['path']}",
         f"{row['aperture']}，{float(row['noise_level_nominal']):.0%}，共用 {row['object_id']} 双留出"]
         for row in ledger],
    )
    operators = [
        ("d_cie_te_reference", "TEFluxReference.solve, receivers", "CPU",
         "二维独立入射源 H_z 守恒有限体积与 PML", "单列组装、LU、右端和实际进程费用", "te_fvm.py"),
        ("d_cie_te_open_vie", "TEOperator.apply, adjoint, solve", "CPU",
         "二维开放域 Ex/Ey 胞心并矢 FFT 与圆单元 Green 自项", "FFT 与原频物理审计入在线墙钟", "te_operator.py"),
        ("d_cie_te_soft", "JointSolver.step, Physics.audit", "CPU",
         "共同软 FFT-TSOM 下的 E-CIE-I、D 等价、纵向加权 D-CIE", "完整候选时间与 CPU", "invert_online.py"),
        ("d_cie_rt0_open", "CartesianComplex, flux_map", "CPU",
         "二维和三维开放域面通量、边环量与 Duffy 积分", "制造平板、增阶误差和 Gauss 残差", "compatible_flux_audit.py"),
    ]
    write_table(
        registry / "OPERATORS.csv", "operator,entry,device,workload,accounting,workspace_file,repo_file",
        [(*operator, f"{STUDY}/{path}", f"{STUDY}/{path}") for *operator, path in operators],
    )


if __name__ == "__main__":
    main()
