# Fresnel 实测复算

[实测结果](REPORT_ZH.md) ｜ [训练与反证设计](FREEZE_ZH.md) ｜ [主报告](../index.html)

## 输入和版本

工作根目录为 Inv_SLAM。原始数据与标准件处理按 [原观测合同](../../port_maxwell_gpu_fresnel_20261207/refine/PACKETS_ZH.md) 和 [原始仪器转移](../../port_maxwell_gpu_fresnel_20261207/refine/TWOSPHERES_ZH.md) 恢复。数据族为 `fresnel3d_iop2009_pp13_tp5_20261208`，官方处理视图。原实测来自 [Geffrin 和 Sabouroux 的 IOP 数据](https://doi.org/10.1088/0266-5611/25/2/024001)。目录包括以下文件。

- `.artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed` 内的 `calibration.json`、`target-01_fit.npz`、`target-03_fit.npz`、同编号 `*_predict_keys.npz`，分别来自 TwoSpheres 仪器转移、TwoCubes 和 CubeSpheres。拟合脚本不读取目标留出波。带外频率的仪器参数仅来自独立标准件。
- 离线判断需要 `scorer_raw/target-01_held.npz`、`scorer_raw/target-03_held.npz`，以及 `colab_t4/fresnel_verified_sealed/iop_processed/target-*/{cie,dbim,dbim_continuation}` 内的原始材料、预测与记录，均在同一原研究产物目录。核对基准表 `research/port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv`。没有随本轮再发布实测波形或可反推出训练波的输入缓存。
- 代码直接使用原研究 `research/port_maxwell_gpu_fresnel_20261207/refine` 的 `fresnel_dbim.py`、`kernel3.py`、`cie3d.py` 和 `fresnel_geometry_score.py`。实测工作在 Apple Silicon Mac、Python 3.13、NumPy 2.5.3、SciPy 1.18.1 上完成，作图使用 Matplotlib，网页使用 Python-Markdown。所有线性代数与波形均为双精度。独立进程单线程，原 T4 计时分开列示。

## 只读图与表

仅需 [完整材料及各次审计的候选数组](evidence/materials.npz)、[计时轨迹](evidence/timecourse.csv)、[内层残差](evidence/inner.csv) 和 [逐臂分数](evidence/summary.csv) 即可运行 `figures.py`。数组键 `target-01_ref`、`target-03_ref` 为含分数占比的标称实对比度，`target-##_臂名` 为全盒 24³ 的对应估计。每件的 `*_idx` 为按 C 连续存储的活动体素索引。各臂 `*_proposals` 按轨迹的 `array` 行号取值，包含拒绝与超时试探，回填索引外为零。重绘不读任何目标留出数组。只验证派生证据时运行 `verify.py`，其独立重选 210 秒内最佳审计点，复算名义材料误差、IoU、纯内部和背景、全谱及掩码反馈界，依赖 NumPy 和已发布的 `evidence` 目录。它不验证受限实测复波，原波核验需要上一节列出的输入。

## 从原训练测量重跑

在独立检出目录下执行。示例中 `python` 指装有所需依赖的解释器，可将其换成 `Gaussian/.venv_nn/bin/python`。复跑计时会受同机并发负载影响。演示命令按臂顺序执行，原轮将不同臂和物体分给独立的单线程队列。截止后回到最近的合法最佳候选。脚本按本轮路径写入图表，建议在复算副本中运行以保留首轮计时。

```sh
F=research/pm_ext_p2_fixedpoint_spectral_20261212/fresnel
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export FRESNEL_P2_OUT=.artifacts/pm_ext_p2_fixedpoint_spectral_20261212/fresnel_replay
python "$F/physics.py"
python "$F/check_mask.py"
python "$F/tail_dpcs.py"
python "$F/campaign.py" --arms CIE-I PS-CIE-I
python "$F/campaign.py" --arms PS-CIE Port-DR DBIM DR CIE
python "$F/evaluate.py" all
python "$F/pairs.py"
python "$F/masked_spectrum.py"
python "$F/diagnostics.py"
python "$F/dr_audit.py"
python "$F/verify.py"
python "$F/tables.py"
python "$F/figures.py"
python "$F/render_pages.py"
```

仅复跑一臂可用 `--targets target-01 --arms PS-CIE-I`。各目录的 `sealed.npz` 含候选、最佳材料和未加增益的训练波，`receipt.json` 含时间和原物理审计，`prediction.npz` 含预测键和仪器映射后的复波，`readout.json` 含读出时间。目录臂名分为 `DBIM`、`CIE-I`、`PS-CIE-I`、`CIE`、`PS-CIE`、`DR`、`Port-DR`。后四者均与 DBIM 共用 LM 外层。只复算评分时，将已有各臂产物放入 `FRESNEL_P2_OUT` 指定目录下的 `target-01/<arm>` 与 `target-03/<arm>`，运行 `evaluate.py score`。追加同接受步数的留出评估需要先用 `physics.py` 生成支撑和 `evaluate.py prepare` 生成读出矩阵。已生成的 `held_operators` 与 `input` 为本轮临时缓存，应只复用于同一输入。切换数据使用新路径。谱诊断以封存 DBIM 材料为准，诊断同时记录 FFT 测试、导数差分、加载还原与固定点等式的误差。

[加载掩码测试](evidence/mask_checks.csv) ｜ [经典 CIE-I 与直接端口修改的配对步数](evidence/paired_cie.csv) ｜ [LM 同接纳数](evidence/paired_steps.csv) ｜ [墙钟前缀](evidence/paired_time.csv) ｜ [原始 T4 重算](evidence/original_t4.csv) ｜ [逐频盲测](evidence/held_by_frequency.csv)
