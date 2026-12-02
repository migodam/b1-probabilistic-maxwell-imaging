# 复现方向 3 的原频盲测

## 结果和数据

在既有 B1 仓库中运行本研究目录。在线源码复用已发表的 [原频读出](../tm_information_boundary_20261202/baseline_methods.py) 和相应物理依赖。上游项目目录不齐时，发行数据包可直接重建冻结语料。 [研究发行包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/dir3-sampling-routed-ap-20261202)

发布包含 193 条合成训练输入和离线评分档案，以及 22 条 Fresnel 的掩码和标定算子。下载五份原 `.exp` 后在本地重建 Fresnel 复场，所需文件名和期刊链接见移植说明。算子模板保留原几何和空场拟合参数。 [移植数据说明](PORTABLE_INPUTS_ZH.md)

```sh
python -m pip install -r requirements.txt
python portable_inputs.py restore --bundle ./reproduction \
  --raw-dir ./fresnel_original --output ./data_reproduced
```

在原 Inv_SLAM 项目可用 `prep_data.py` 按档案来源装配本地 `data/`。`audit_data.py` 重新检查原始复数、训练合法性、去互易、端口角色和观测来源。 [数据合同](DATA_CONTRACT_ZH.md) · [注册及暴露](DATA_REGISTRY_ZH.md)

正式主跑环境为 macOS 的 Mac16,10，Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1 和 threadpoolctl 3.7.0。图由 Matplotlib 3.11.1 生成。

## 主反演和离线评分

```sh
python test_engine.py
python test_independent.py
python astra_math_witnesses.py

python run_campaign.py --data-root ./data_reproduced \
  --manifest ./data_reproduced/manifest.json --workers 5 \
  --synthetic-seconds 6 --measured-seconds 18 --out ./results/main

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python score_campaign.py --data-root ./data_reproduced \
  --manifest ./data_reproduced/manifest.json --sealed ./results/main \
  --out ./results/audit --workers 5
```

各工作者一条 BLAS 与 FFT 线程。单观测内各臂串行，臂顺序固定置换。不同主机负载可能改变墙钟前实际审计到的候选。对已发布结果的确定性复算，应以发布的封存预测为输入，跳过重新反演，重新执行独立评分。状态正常的已封存主臂若在同一目录重跑会被复用，改变预算时另选输出目录。

## 次级与独立物理检查

在主矩阵封存后，`sh run_followups.sh <Python路径> ./data_reproduced ./results` 会统一执行次级对照、按阶段触发 36 s 暗室原组可达性试验以及独立评分。也可按以下分段运行。

```sh
python run_correction.py --data ./data_reproduced \
  --manifest ./data_reproduced/manifest.json --sealed ./results/main \
  --out ./results/corrected --workers 5
python score_campaign.py --data-root ./data_reproduced \
  --manifest ./data_reproduced/manifest.json --sealed ./results/corrected \
  --out ./results/correction_audit --workers 5

python route_return_audit.py --data-root ./data_reproduced \
  --receipt-root ./results/main --out ./results/route_return_audit.json
python shell_menu_audit.py --data-root ./data_reproduced \
  --sealed ./results/main --out ./results/shell_menu_audit
```

同秩随机弱空间比较在登记子集上重跑 `air_ap,air_ap_control` 两臂。闭壳两个观测另在 30 s 下重跑原十臂。次级结果各在独立目录，主表用 6/18 s 结果。

```sh
python run_campaign.py --data-root ./data_reproduced --manifest ./data_reproduced/manifest.json \
  --subset route_control --arms air_ap,air_ap_control --out ./results/route_control --workers 5
python score_campaign.py --data-root ./data_reproduced --manifest ./data_reproduced/manifest.json \
  --subset route_control --arms air_ap,air_ap_control --sealed ./results/route_control \
  --out ./results/route_control_audit --workers 5
python run_campaign.py --data-root ./data_reproduced --manifest ./data_reproduced/manifest.json \
  --subset closed_shell --synthetic-seconds 30 --out ./results/shell30 --workers 2
python score_campaign.py --data-root ./data_reproduced --manifest ./data_reproduced/manifest.json \
  --subset closed_shell --sealed ./results/shell30 --out ./results/shell30_audit --workers 2
```

```sh
python summarize_campaign.py --manifest ./data_reproduced/manifest.json \
  --audit ./results/audit --sealed ./results/main --diagnostic-audit ./results/route_control_audit \
  --out ./results/summary
python report_tables.py --manifest ./data_reproduced/manifest.json
python plot_campaign.py --manifest ./data_reproduced/manifest.json --data ./data_reproduced
python astra_verdict.py --data-root ./data_reproduced --scored ./results/audit \
  --sealed ./results/main --out ./results/astra_verdict.json
```

每个预测由 `.npz` 和同名 `.json` 配套。记录按时候选的材料、复拟合场、完成时刻、状态残差、采样幅度和全部路由事件。真实 Fresnel 拟合和留出复场来自期刊原始读数，发布包只包含预测、掩码及评分指针。独立核验文件及对应结果表在研究目录和发行包。 [独立核验](INDEPENDENT_VERIFICATION_ZH.md)
