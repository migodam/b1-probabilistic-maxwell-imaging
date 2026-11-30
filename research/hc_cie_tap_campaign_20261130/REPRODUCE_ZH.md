# 复现入口

从 Inv_SLAM 项目工作区进入本轮目录。历史数据和报告均从原位置读入。便携目录仅需本轮源码和冻结公共输入包即可进行物理逆解。Mac 复算使用 NumPy、SciPy、Torch 和 Matplotlib，GPU 路线使用 XINAN 上 PyTorch 2.6.0+cu124 与 RTX 4060 Laptop GPU。大文件保持本轮外置存储或独占远端目录。

## 已读输入与导出

- 带噪声、阵列和实测原件见[输入合同](INPUTS_ZH.md)，上一轮原基线见 Inv_SLAM 的 .artifacts/hc_cie_vl_benchmark_20261129。
- 用 campaign_inputs.py 取得 stage1_online 与 supplement_online。命令和原回执见[输入合同](INPUTS_ZH.md)。合成预测包的数值读入可在无真值的机器完成。原实测文件遵循 Fresnel 的发布渠道，便携实测训练文件仅在本轮内部使用。
- 所有开发、压力、训练命名空间的独立种子和材料映射由 synthetic_forward.py 固定。独立材料和实物是统计单位。
- GPU 核与守门由 gpu_solver.py、cuda_loop.py、physics_avl_cie.py 实现。verify_gpu_solver.py 和 krylov_pressure.py 提供逐源数值核验。旧 CPU 比较为保留公式的 cpu_reference.py 可携提取。
- 公开证据包包含封存评分、派生材料、预测复场和正演审计。复跑已归档的实测与合成观测使用原工作区的数据合同。原始 Fresnel 实测读数沿原作者发布渠道取得。

## 历史 Stage 1 与配对

在 CUDA 主机运行下列命令。阶段 1 各臂统一为每阶段 300 步、每 50 步审计。

~~~
python -B campaign_inputs.py export-stage1 --bundle stage1_online
python -B verify_gpu_solver.py --device cuda --stage-graph --output verification/GPU_KERNEL_CHECK_CUDA.json
python -B eval_all_benchmarks.py solve --suite stage1 --bundle stage1_online --out results/stage1_cuda --backend cuda_graph --gamma 10
~~~

将预测和回执带回完整工作区，统一离线评分。

~~~
python -B eval_all_benchmarks.py score --suite stage1 --out results/stage1_cuda --backend cuda_graph --csv results/stage1.csv
python -B eval_all_benchmarks.py gate --csv results/stage1.csv
python -B benchmark_statistics.py --scores results/stage1.csv --output results/paired_statistics.json --markdown results/paired_statistics.md
python -B timing_bench.py --bundle stage1_online --output results/timing --repeats 2
~~~

修订版的公开 Green 界、可观测材料幅值和收发几何决定分支。精确实盒 field-current DR 实现在 repair_dr.py，数值验证在 verify_dr_projection.py。对 72 件作研发对照，先封存两臂的完整预测。再用选定方法重跑 84 件，单独记闸门。下面的 `METHOD` 由本轮闸门回执的 `method` 取值。

~~~
METHOD=$(python -c 'import json; print(json.load(open("results/repair06_stage1_gate.json"))["method"])')
python -B eval_all_benchmarks.py solve --suite stage1 --bundle stage1_online --out results/repair06_stage1 --backend cuda_graph --arms "$METHOD"
python -B eval_all_benchmarks.py score --suite stage1 --out results/repair06_stage1 --backend cuda_graph --arms "$METHOD" --csv results/repair06_stage1.csv
python -B eval_all_benchmarks.py gate --csv results/repair06_stage1.csv --method "$METHOD" --gate-json results/repair06_stage1_gate.json
python -B verify_fine_solve.py --device cuda
~~~

补充观测运行 supplement_dispatch.py，原样保留实际冻结的来源。脚本 `--all-gpu` 使主对照在 same-device 上重跑，`--weights` 可加入三个网络。依 supplement_plan.json 的 stage1_existing、with_archive 与 new_inputs 分组评分。初版和修订物理回执都复用真实已付的预测。aliases 复用相同物理观测。用 assemble_report.py 的可重复 --scored 选项登记实际完成的评分文件。

## 压力和图

~~~
python -B synthetic_forward.py pressure --out results/pressure_final --device cuda
python -B eval_all_benchmarks.py solve --suite generated --generated results/pressure_final --out results/pressure_final_cuda --backend cuda_graph --steps 30 --stride 30 --arms "bp,nie,hard_cie,soft_cie,$METHOD,bp_unet,avl_cie_net" --weights weights
python -B eval_all_benchmarks.py score --suite generated --generated results/pressure_final --out results/pressure_final_cuda --backend cuda_graph --arms "bp,nie,hard_cie,soft_cie,$METHOD,bp_unet,avl_cie_net" --csv results/pressure_final.csv
python -B pressure_krylov.py --directory results/pressure_final --objects 0 3 6 7 --out results/pressure_final_krylov.json
python -B pressure_krylov.py --directory results/pressure_final --objects 0 6 --robust --out results/pressure_robust_krylov.json
python -B vector_stress.py --reference inherited_vector_source --output results/vector
~~~

正演不合格的条件留在 manifest 的 generation_failures 和独立回执。只有已合格细网正演能进入反演。物理和网络前处理费用与离线真值评分分开。

## 有条件的训练

阶段 1 回执必须授权训练。独立训练和验证材料各有种子和 96² 无损精度回执。训练器会复核每个实际输出的种子、栅格和材料支撑。权重按独立验证集损失冻结。零微调推理复用这批权重。操作细节见[阶段二合同](STAGE2_FROZEN_ZH.md)。

~~~
python -B leakage_audit.py --gate results/repair06_stage1_gate.json --out LEAKAGE_AUDIT.json
python -B synthetic_forward.py train --out tap_train --gate results/repair06_stage1_gate.json --device cuda
python -B synthetic_forward.py validation --out tap_validation --gate results/repair06_stage1_gate.json --device cuda
python -B train_compensator.py --gate results/repair06_stage1_gate.json --audit LEAKAGE_AUDIT.json --train tap_train --validation tap_validation --output weights --feature-workers 3 --dense-second-features
python -B campaign_inputs.py export-supplement --bundle supplement_online
python -B supplement_dispatch.py --bundle supplement_online --out results/tap_frozen_cuda --all-gpu --method "$METHOD" --weights weights
~~~

## 由封存结果重建七表及图集

复用同一次观测的别名不会增加费用。原始 R13/R14、SRAP 与压力网格的材料真值从各自离线归档读入。发布目录附有原基准的评分 CSV。分组 CSV 与原预测接入后，在 `zsh` 或 `bash` 执行以下流程。

~~~
scored=(results/stage1.csv results/repair06_stage1.csv results/tap_frozen_stage1_existing.csv results/tap_frozen_with_archive.csv results/tap_frozen_new_inputs.csv results/pressure_final.csv)
report_args=()
for score in "${scored[@]}"; do report_args+=(--scored "$score"); done
python -B benchmark_statistics.py --scores "${scored[@]}" --target avl_repaired --supplement-plan results/tap_frozen_cuda/supplement_plan.json --output results/paired_final.json --markdown results/paired_final.md
python -B network_diagnostics.py --scores "${scored[@]}" --predictions results/tap_frozen_cuda --predictions results/pressure_final_cuda --out results/network_diagnostics.json
python -B assemble_report.py --verify-final "${report_args[@]}"
python -B make_paper_figures.py --predictions results/stage1_cuda --predictions results/repair06_stage1 --predictions results/tap_frozen_cuda --predictions results/pressure_final_cuda --out figures/final
python -B assemble_report.py --verify-final "${report_args[@]}"
~~~

仅从证据包重建表格时，`assemble_report.py` 可用 `--archive reference/vl_benchmark_20261129.csv` 指定上轮原表。直接从本项目重新评分和制图时，按[输入合同](INPUTS_ZH.md)接入原离线工作区的材料及端口归档。
