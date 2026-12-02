# 按原观测复算 Dir4

本轮求解是二维标量 TM。比较文件用 \(\chi=\varepsilon_r-1\)。将本目录放在 Inv_SLAM 下的 `.artifacts/breakthrough_20261202/dir4_test_time_physics_inr/`。脚本从原相对路径读历史档案。[父观测、来源和可获取位置](COHORT_METHODS_ZH.md) · [比较合同](FROZEN_DESIGN_ZH.md)

建议环境为 Python 3.13、NumPy 2.5.3、SciPy 1.18.1、PyTorch 2.14.0、Matplotlib 3.11.1。本轮用项目 Mac 环境。RTX 阶段使用设备登记中的 PyTorch CUDA 与祖先程序兼容的 cuDSS 0.4。小格的 Maxwell 双精度基准为稠密 LU，九点复移位仅作 Krylov 右预条件器。所有实付臂都保存独立实盒、实际设备、审计时间、总墙钟及调用频次。

## 数据和核验

在 Inv_SLAM 根目录运行。拟合脚本不加载 GT 或留出。合成真值和暗室留出由计分脚本在相应预测封存后打开。

```sh
dir4=.artifacts/breakthrough_20261202/dir4_test_time_physics_inr
py=Gaussian/.venv_nn/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
"$py" "$dir4/data_online.py"
"$py" "$dir4/data_topology.py"
"$py" "$dir4/data_audit.py"
"$py" "$dir4/data_topology_reference.py"
"$py" "$dir4/verify_baselines.py" --large-soft --registered   "$dir4/data/online/bp2_20261202_shell_TM_pw18x36_train12x24_noise05__n24.npz"   "$dir4/data/online/bp2_20261202_shell_TM_pw18x36_train12x24_noise05__n48.npz"
"$py" "$dir4/verify_inr.py"
"$py" "$dir4/field_cost.py"
```

独立回执检查原频复场、材料切线、伴随、连续坐标梯度及中心差分。[经典核验](BASELINE_VERIFICATION.json) · [坐标场核验](INR_VERIFICATION.json) · [数据与掩码核验](DATA_VERIFICATION.json) · [单独网络计时](FIELD_COST.json)

## 拟合、封存、评分

工程夹具和 Mac 32² 机制试验为两套不同上限。按具体结果文件的 `budget`、`max_steps`、`seed`、`initial` 重跑。下列正式入口覆盖 Mac 32² 五件与 Austria 六条件。

```sh
"$py" "$dir4/runner.py" --out "$dir4/runs/mac_ablation32" --lane base --lane austria --grid 32 \
  --methods rff,rff_fixed,rff_q3,rff_matched,fourier_matched,pixel_tv,siren,levelset,adam,gn,dbim_tv,soft_cie,hard_cie,nie,som \
  --budget 15 --steps 40 --classical-steps 150 --workers 3 --log-lanes
DIR4_PYTHON="$PWD/$py" sh "$dir4/run_mac_followup.sh"
"$py" "$dir4/score.py" --run "$dir4/runs/mac_ablation32" --out "$dir4/score/mac_ablation32" --images
"$py" "$dir4/render_evidence.py" --scores "$dir4/score" --out "$dir4/figures"
```

`seal.json` 枚举已交终端预测。有审计但无人通过的臂保留结果状态并在计分视为缺失。每臂 JSON 按 `wall` 登记候选物理验收时间。相邻 NPZ 按 `array_index` 储存共同训练目标的创新低点及最后已付提议。按前缀取目标最小者。保留真实形状、视场内连续误差和观测核验风险的边界。Fresnel 未见端口用原频训练后材料在相应物理端口重解。

96² 拓扑原始场重放记录在本地 `data/private_topology/manifest.json`。独立参考 FVM 重放使用 `audit_subpixel.py --help` 的已封存输入和网格选择。可用两 CPU 工作进程并保留每条细网回执。32² 每格单点和 3×3 面积积分走同一传播核。48² 另建格算子。两档独立 FVM 分别为每波长 73 和 109 点。

暗室 Mac 的同费用原型使用四个 2001 条件和一个预先指明的 2005 原条件。2001 位于登记的 24² 格，2005 保持登记的 60² 校准。每次独立运行使用真实的掩码和实际迭代上限。

```sh
"$py" "$dir4/runner.py" --out "$dir4/runs/mac_fresnel2001_240s" --lane fresnel --match fresnel_2001 --grid 24   --methods rff,dbim_tv,soft_cie_900,dbim --backend dense --budget 240 --steps 56   --classical-steps 900 --measured-long-steps 900 --workers 1
"$py" "$dir4/runner.py" --out "$dir4/runs/mac_fresnel2005_90s" --lane fresnel --match FoamDielExtTM_8GHz_6tx__dualhold --grid 60   --methods rff,dbim_tv,soft_cie_900,dbim --backend nine_cpu --budget 90 --steps 56   --classical-steps 900 --measured-long-steps 900 --workers 1
```

对在运行中的成果，`runner.py` 只恢复同参数完整臂。停止或外机资源中断后的残缺臂保留独立回执。外机调度每次探查已有进程，确认持续空闲后上传拟合包，并在正式队列前做 CUDA 双精度算子验证。预测回传后仍在本机按上述封存流程评分。Mac 与 RTX 的前缀分开。

拟合输入若由数据所有者限制传播，按[官方 Fresnel 2001](https://doi.org/10.1088/0266-5611/17/6/301)及[官方 Fresnel 2005](https://doi.org/10.1088/0266-5611/21/6/S09)取得。发布网页提供派生图、误差及合法的复现代码。
