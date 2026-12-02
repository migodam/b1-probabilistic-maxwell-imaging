# 双极化界面反演复现

解压包根保留项目的原相对路径。合成复测均使用复双精度。正式研究的机器为 Apple M4、Python 3.13.13，计算使用单线程 BLAS，方法和预算按观测配对。复算时墙钟结束前的迭代数由实际主机负载决定。复核报告数字可以直接使用已封存的选点、复端口、评分和时间回执。

旧数据由上一轮 109 点/波长参考保存，公开包附需要的原观测和独立 FVM 端口文件。Fresnel 原件由实测方提供，须从原数据入口恢复到下面命令给出的两个子目录的同一父文件夹，或用参数指定。2001 需 dielTM_dec8f.exp、twodielTM_8f.exp，2005 需 FoamDielInt、FoamDielExt、FoamTwinDiel 各自的 TM/TE .exp。 [Institut Fresnel 原始资料](https://www.fresnel.fr/3Ddatabase/) · [2001 采集原文](https://doi.org/10.1088/0266-5611/17/6/301) · [2005 采集原文](https://doi.org/10.1088/0266-5611/21/6/S09)

~~~sh
study=.artifacts/breakthrough_20261202/dir1_bie_dualpol_interface
python3 -m venv "$study/venv"
. "$study/venv/bin/activate"
python -m pip install -r "$study/requirements.txt"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 MKL_NUM_THREADS=1
~~~

## 从发布证据复核

`evidence/` 收录解析圆柱、形状和介电梯度、伴随内积、原频与配对参考端口、候选资格及独立重放。`run/scored/matrix.csv` 按个体、观测、方法和极化列出材料和复场。`run/scored/comparisons.json` 保存 16 件对象各自的四个配对条件、胜负和中位改善的次序统计区间。`run/spectra/` 的复数矩阵包含去除介电幅值方向前后的灵敏度。公开包附实测重建预测及所用掩码，复算时从原件恢复实测目标场。`figures/` 的 εr 色限统一为 [1,8]。

~~~sh
python "$study/src/compare_results.py"
python "$study/src/figures_study.py"
~~~

## 重新整理观测和运行

使用新的输出目录可以保留发布的证据。新队列在看到盲结果前按匿名材料固定。参考生成器独立于 BIE 和像素线上求解器，利用贴合三角网的三次有限元、复坐标外层和体积分读出。使用已生成的数据时可以直接从允许输入目录开始。线上求解器只用带噪训练复场及采集信息。离线数组用于参考生成、正演核验和封存后的评分。

~~~sh
dir1_new="$study/replication"
dir1_raw=research/delegated/a2_literature/data
python "$study/src/prepare_observations.py" --out "$dir1_new" --raw "$dir1_raw"
python "$study/run/sealed/generate_fresh.py" --out "$dir1_new" --workers 2
python "$study/src/release_inputs.py" --run "$dir1_new"
python "$study/src/run_matrix.py" "$dir1_new"/online_input/*.npz \
  --output "$dir1_new/online_predictions" --ledger "$dir1_new/matrix_ledger.jsonl" \
  --fresh-ready "$dir1_new/FRESH_READY.json" --workers 4
python "$study/src/predict_unseen_fresh.py" --run "$dir1_new"
python "$study/src/seal_outputs.py" H --run "$dir1_new"
python "$study/src/seal_outputs.py" F --run "$dir1_new"
python "$study/src/seal_outputs.py" N --run "$dir1_new"
python "$study/src/spectral_audit.py" --run "$dir1_new" --group historic
python "$study/src/spectral_audit.py" --run "$dir1_new" --group fresh
python "$study/src/spectral_audit.py" --run "$dir1_new" --group fresh --refined-open --workers 1
python "$study/src/physical_modes.py" --run "$dir1_new"
python "$study/src/open_cavity_audit.py" --run "$dir1_new"
python "$study/src/graded_material_audit.py" --run "$dir1_new"
python "$study/src/score_study.py" --run "$dir1_new" --workers 3
python "$study/src/compare_results.py" --run "$dir1_new"
python "$study/src/verify_study.py" --run "$dir1_new" --offline --groups HFN
python "$study/src/figures_study.py" --run "$dir1_new" --out "$dir1_new/figures"
~~~

单个观测的复核入口为 `src/invert.py` 或 `src/invert_pixels.py`，传输入 NPZ、独立输出目录和 `--mode tm|dual --wall-seconds 45`。像素法另用 `--method soft_cie|nie|dbim`。公共计时在同一观测的进程一次导入后，逐方法计费从训练读入开始，连同初始化、预计算、候选多极化正演审计和选点时刻。公共进程导入和每方法费用都有台账。只有按预算完成的原物理候选可选，选点只依据拟合信息。

受控边界积分和三次有限元的复数前向采用同一个时谐约定。执行 `src/bie_verify.py --help`、`src/bie_legacy_audit.py --help` 以及 `src/bie_endpoint_audit.py --help` 可查看独立数值复核的路径参数。Fresnel 样本使用 4 GHz，入射采用空场估计的点线源强度，源留出、收留出和双留出由复端口掩码定义。模型校准偏差随实测图表交付。
