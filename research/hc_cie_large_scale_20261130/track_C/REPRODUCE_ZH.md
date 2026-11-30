# Track C 复现

研究根目录为 Inv_SLAM。以下命令在本轮目录运行。合成生成和离线评分使用 NumPy、SciPy 和 PyTorch。本轮学习与在线复算使用 XINAN RTX 4060 Laptop GPU 和 Torch 2.6.0+cu124。旧方法的 CUDA Graph 配置从 TAP 复用。候选以同机 CUDA eager 执行。默认用记录过的复数单精度，难解原频审计的双精度回退逐件登记。

## 训练

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B train_data.py prepare --directory train_data --views 3 --workers 2
python -B train_current.py --data train_data --out weights --device cuda --epochs 16 --batch 16 --threads 1
python -B develop_policy.py --prepare
python -B develop_policy.py --weights weights --out INFERENCE_POLICY.json
python -B train_data.py prepare --directory train_data_verify --train-count 16 --validation-count 8 --views 2 --workers 2
python -B verify_vl_physics.py
```

四个训练文件不导入评测加载器。生成集 1,536 件拟合与 192 件固定验证来自独立角色种子，验证损失决定每臂保留哪一轮权重。选在线原频标量修正的额外 32 件用验证角色的互斥编号 8100–8131，二维材料和留出端口共判。`--resume` 接续上一完整权重轮。首个数值不稳定的代码版本和实际训练日志留在 `reference/training_v1/`，其权重没有用于本轮交付。

## 在线求解

把 `HC_CIE_TAP_ROOT` 指向已有 TAP 源根。Mac 上缺省指向同级 `.artifacts/hc_cie_tap_campaign_20261130/`。需有 TAP 的 `supplement_online/` 公开算子和测量，以及 `weights/WEIGHTS_FROZEN.json` 和 `weights/avl_cie_net.pt`。用 `--bundle` 与 `--weights` 指向对应副本。禁止把离线真值或未见端口放到在线机器的工作包里。

```sh
python -B eval_inputs.py --suite all --manifest PUBLIC_MANIFEST.json
python -B grid_transfer.py prepare
python -B baseline_eval.py solve --manifest PUBLIC_MANIFEST.json --out predictions_cuda --backend cuda_graph
python -B grid_baselines.py --out predictions_grid36_cuda --backend cuda_graph
```

新方法每臂使用 `INFERENCE_POLICY.json` 中预先固定的 `direct` 或 `scale`。若两臂都固定 `direct`，一次运行如下。若有不同选择，使用 `--arms` 给定单臂并传入对应策略。无学习的八步使用 `direct`。

```sh
python -B infer_current.py --manifest PUBLIC_MANIFEST.json --out predictions_cuda --weights weights --backend cuda_graph
python -B infer_current.py --manifest grid_transfer_public/MANIFEST.json --grid-bundle grid_transfer_public \
  --out predictions_grid36_cuda --weights weights --backend cuda_graph
```

## 封存、评分与计时

```sh
arms=soft_cie,avl_repaired,avl_cie_net,iclm_vl,vl_som_net,unrolled_physics
python -B baseline_eval.py seal --manifest PUBLIC_MANIFEST.json --out predictions_cuda \
  --backend cuda_graph --arms "$arms" --seal PREDICTION_SEAL.json
python -B grid_transfer.py seal --predictions24 predictions_cuda --predictions36 predictions_grid36_cuda \
  --backend cuda_graph --arms "$arms" --seal GRID_PREDICTION_SEAL.json
python -B baseline_eval.py score --manifest PUBLIC_MANIFEST.json --out predictions_cuda \
  --backend cuda_graph --arms "$arms" --seal PREDICTION_SEAL.json --scores offline/scores.csv
python -B grid_transfer.py score --predictions24 predictions_cuda --predictions36 predictions_grid36_cuda \
  --backend cuda_graph --arms "$arms" --seal GRID_PREDICTION_SEAL.json --scores offline/grid_scores.csv
python -B audit_layers.py --predictions predictions_cuda --seal PREDICTION_SEAL.json --output offline/layers.csv
python -B time_fresnel.py --weights weights --output offline/time_fresnel.json --repeats 2
python -B analyze_track_c.py
python -B analyze_mechanism.py
python -B plot_track_c.py --seal PREDICTION_SEAL.json --grid-seal GRID_PREDICTION_SEAL.json \
  --grid-predictions predictions_grid36_cuda
python -B make_report.py
```

原始实测的获取、校准和掩码沿用 TAP 公开记录。留出端口评分器求解可信的原频状态并保存实际复场预测。`offline/heldout_predictions/` 和 `predictions_cuda/` 合并同一主观测 ID。每次计时也保存对应的材料数组，用于和质量端点对比。按正式权重选择 `time_fresnel.py` 的 `--iclm-policy` 与 `--som-policy`。计时优先使用空闲设备。其他任务长时占用时，采用同机、各臂轮转的重复实测，保留 GPU 进程与负荷并在结论明确计时条件。

[上一轮 TAP 复现说明](../../hc_cie_tap_campaign_20261130/REPRODUCE_ZH.md) · [原始观测来源](../../hc_cie_tap_campaign_20261130/INPUTS_ZH.md) · [本轮入口](CHAT_HANDOFF.md)
