# Track A 复现入口

先读 FROZEN_A_ZH.md。将来源包、6λ/8λ/10λ 原始证据包和全量分析包解压到同一目录。对应文件落在 vendor、dataset、results/online、results/score、results/a2 和 results/final。Python 依赖 NumPy、SciPy、Torch、Matplotlib，来源包已带原 TAP 的盘元算子、CIE 更新和评分模块。用原带噪观测和原复场复核结果可在 CPU 完成。

各次封存所附的表、图和核验回执保留报告中的相对路径。大文件在分频原始包内各保存一份。工作区的 `dataset_main_m4` 和 `dataset_contrast_m4` 合入 `dataset`，分批反演回执合入 `results/online/receipts`，分批算子回执合入 `results/a2/rows`。原案号和文件名沿用。

## 用原封存结果复核

采集核验按原索引比较训练并集和独立发射。正式对照核验从已保存的候选、费用和端口复场重算打分及选点。分析使用同一组封存数据，另写复核输出。

~~~text
python -B verification/verify_acquired_inputs.py --main dataset --contrast dataset --out results/replayed/acquired_inputs.json
python -B verification/verify_sealed_comparisons.py --a2 results/a2 --predictions results/online --scores results/score --data dataset --out results/replayed/formal_all.json
python -B analyze_a.py --out results/replayed/analysis --predictions results/online --scores results/score --data dataset --sealed --a2 results/a2 --aperture results/APERTURE_SPANS.json
~~~

## 在 CUDA 主机重跑五个网格

下面从来源包根目录运行。原 RTX 4060 计时环境为 PyTorch 2.6.0+cu124、CUDA 12.4 和 cuDSS 0.4.0.2，正式逆解采用封存的 r05 代码。每档预算读取 BUDGET_A.json，源文件包内也保存用于定预算的那条正伴回执。重新运行的墙钟和由共同截止时间产生的选点应随实机报告。

~~~powershell
python -m zipfile -e dispatch/code_r05.zip code_r05
python -m pip install --no-deps --target code_r05/deps nvidia-cudss-cu12==0.4.0.2
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$null = New-Item -ItemType Directory -Path results/replayed -Force
python -B code_r05/verification/verify_large_helmholtz.py --device cuda --backend cudss --output results/replayed/cuda.json
if ($LASTEXITCODE) { throw "Original-equation solver check failed" }

$grids = [ordered]@{
    '6' = @(96, 128)
    '8' = @(128)
    '10' = @(160, 192)
}
$budget = (Get-Content BUDGET_A.json -Raw | ConvertFrom-Json).seconds
foreach ($scale in $grids.Keys) {
    python -B code_r05/benchmark_a2.py run --data dataset --output results/replayed/a2 --scales $scale --device cuda --backend cudss
    if ($LASTEXITCODE) { throw "A2 failed at $scale wavelengths" }
    foreach ($side in $grids[$scale]) {
        $cell = '{0}:{1}' -f $scale, $side
        $seconds = $budget.PSObject.Properties[$cell].Value
        foreach ($panel in @('main', 'sampling')) {
            python -B code_r05/run_a.py --data dataset --out results/replayed/online --panel $panel --scales $scale --sides $side --seconds $seconds --device cuda --backend cudss
            if ($LASTEXITCODE) { throw "$panel failed at $cell" }
        }
    }
}
foreach ($scale in $grids.Keys) {
    $side = $grids[$scale][-1]
    $cell = '{0}:{1}' -f $scale, $side
    $seconds = $budget.PSObject.Properties[$cell].Value
    python -B code_r05/run_a.py --data dataset --out results/replayed/online --panel contrast --scales $scale --sides $side --seconds $seconds --device cuda --backend cudss
    if ($LASTEXITCODE) { throw "contrast failed at $cell" }
}
python -B benchmark_a2.py summarize --output results/replayed/a2
~~~

每件材料的在线带噪场、离线真材料和未见场分别来自 dataset 下的 online 和 offline。原逐源数值回执在 forward。若需要按同一几何与标称噪声重新采集，另写到独立目录。

~~~text
python -B code_r05/large_data.py generate --output results/replayed/dataset --cohort main --device cuda --backend cudss --rhs-chunk 8
python -B code_r05/large_data.py generate --output results/replayed/dataset --cohort contrast --device cuda --backend cudss --rhs-chunk 8
~~~

逆解组全部封存后再启动评分。CPU 离线评分默认最多四个进程，按对象和网格分组。同组同一接收合同的像素平均真材参考共用一次原方程求解。两种留出复场与评分用时均独立保存。

~~~text
python -B score_a.py --data dataset --predictions results/replayed/online --out results/replayed/score --panel main
python -B score_a.py --data dataset --predictions results/replayed/online --out results/replayed/score --panel sampling
python -B score_a.py --data dataset --predictions results/replayed/online --out results/replayed/score --panel contrast
python -B analyze_a.py --out results/replayed/analysis --predictions results/replayed/online --scores results/replayed/score --data dataset --sealed --a2 results/replayed/a2 --aperture results/APERTURE_SPANS.json
~~~

分析分母按独立材料聚类。封存分析目录中的 `TABLES_A_ZH.md` 由原结果生成按网格全表，`RESULTS_SUMMARY.json` 保留逐件、配对和暖材料转移。未实现的合法预算点、稠密内存不可运行者和超时原方程保留分类。开发试验和确认试验使用不同数据角色，分数和配对不混合。 [冻结合同](FROZEN_A_ZH.md) · [原方程与实现](REPORT_A_ZH.md)

同一次封存分析把原选点回执与逐候选离线材料判据对齐。分组的 `recovery_over_paid_time` 给出实际时钟下的当期选点和达标候选曾经出现的上界。主面板的图使用完整组，跨面板汇总在 `unique_recovery_over_paid_time` 去除复用的运行。时间轴保留原任务的调度和审计费用。

封存主组的 common_clock_accuracy 用同一批材料复算各方法在原墙钟上的全图、内部、背景 L2 和 IoU 中位数。每档从四臂全部材料均有原审核候选时开始，逐个沿原训练目标已选中的候选计分。A3_common_clock_material_l2 给出这个共同时间窗的全图 L2 曲线与前沿。已有 6λ 和 8λ 封存目录时可直接合并分析。

~~~sh
python -B analyze_a.py --panels main --scales 6,8 --sealed --out results/replayed/clock_6_8 \
  --predictions results/verified_6lambda_r05/inversions --scores results/verified_6lambda_r05/scores \
  --predictions results/verified_8lambda_r05/inversions --scores results/verified_8lambda_r05/scores
~~~

压力组的每个对象在末网格上有四档峰值。封存汇总按同一对象和方法保留相邻测点的掉队与重新达标区间。四档和两臂评分齐备后，输出该对象四列共色标原图及两条末图，每图同时给 PNG 和 PDF。

同一主组汇总中的 matched_hop_evidence 按原候选索引核对虚拟吸收段的已付原审计、暂时入选及材料达标，保留抛光前和终点的配对留出、材料差值。低频暖材料逐像素相同的配对单独列出。

暖图到终点的末频对照固定各臂实际起跳材料、末频网格和独立 16 发的共同满接收环。physics 只读已封存的预测、原收据和公开观测，在两臂材料逐像素相同时复用一次无损正演。score 在所有暖图复场写入后读真材及封存留出。可从解包后的正式数据直接运行。

~~~sh
for phase in physics score; do
  python -B audit_hop_holdout.py "$phase" --data dataset --predictions results/online \
    --scores results/score --scales 6,8 --out results/replayed/warm_holdout_6_8
done
python -B audit_hop_holdout.py figures --out results/replayed/warm_holdout_6_8
~~~

10λ／160² 的同网格对照在上述两步使用 `--scales 10 --sides 160 --workers 2` 和输出 `results/replayed/warm_holdout_10_160`。192² 对照用 `--sides 192`，输出改为 `results/replayed/warm_holdout_10_192`。图命令读取各自输出。

同批双频对照在原 160² 材料上重算 3λ 独立发射。封存后再与 3λ 原参照和既有 10λ 分数比较。

~~~sh
python -B audit_hop_low_fields.py physics --data dataset --predictions results/online \
  --out results/replayed/low_holdout_10_160
python -B audit_hop_low_fields.py score --data dataset --predictions results/online \
  --high-scores results/replayed/warm_holdout_10_160/SCORES.json \
  --out results/replayed/low_holdout_10_160
~~~

6λ、8λ 的原起始频带复算沿用相同命令，两步都加 `--scales 6,8 --sides 96,128`，输出改为 `results/replayed/low_holdout_6_8`，高频分数改用 `results/replayed/warm_holdout_6_8/SCORES.json`。原复场重算后，评分同时核验平方误差分解中的幅值和归一化实内积。

10λ／192² 的起始频带复算将上述 10λ 命令加 `--sides 192`，分别换用 `results/replayed/low_holdout_10_192` 和 `results/replayed/warm_holdout_10_192/SCORES.json`。

8λ 的同材料细网复算沿用已封存的暖图和末图。每个 128² 像素原样复制到对应四个 256² 子像素，像素平均回到原图时逐元素一致。独立发射、接收和细网采集保持原合同。物理阶段封存原复场和逐源资格后，评分阶段复用上一条命令的粗网暖场与正式末图盲场。

~~~sh
for phase in physics score; do
  python -B audit_fine_hop_holdout.py "$phase" --data dataset --predictions results/online \
    --scores results/score --coarse-warm results/replayed/warm_holdout_6_8 \
    --out results/replayed/warm_holdout_8_fine
done
~~~

将 192² 材料在 384² 原网格上复算，使用相同两步并加 `--scale 10 --workers 2`。粗网暖场改为 `results/replayed/warm_holdout_10_192`，输出改为 `results/replayed/warm_holdout_10_fine`。

开发包沿用 dataset_development 和各开发结果目录。分析包含 publication/catalog 的数据族、观测与算子登记。来源包带交接文档以及同一站点的共享 Markdown 渲染器，解压目录内可直接重建阅读页。

~~~text
uv run --no-project --with Markdown==3.8.2 python -B render_a_site.py --out publication/site_preview --archives publication/archives
~~~

在合并工位上，以本轮的完整封存结果重建归档和实验手册增补。

~~~text
python3 -B register_a.py --out publication/catalog
python3 -B archive_a.py --formal results/from_xinan_formal_r05 --verification verification/formal_all.json --out publication/archives
~~~

下列命令以固定的 6λ 原回执复算稀疏模板局部色散和矩阵行验算。当结果根含 8λ 和 10λ 回执时，同一脚本汇报高低峰同族腔体的配对步数预测。

~~~text
python -B verification/verify_a2_local_symbol.py results/a2 --out verification/helmholtz_dispersion.json
~~~

## 额外开发对照

### 以起始频带复场投影约束方向

两个开发例共用各自既有原暖图和原高频无损最优点。两步的同度量长度、原全波审计及训练目标的选择合同均在源码中固定。在线候选封存后重算两频原盲源。 [合同与伴随推导](results/development_low_field_projection/PROTOCOL_ZH.md)

~~~sh
track_a_projection8=results/development_retained_two_lambda
track_a_projection_case8=$track_a_projection8/cases/large_development_0005__8l
track_a_projection10=results/development_10lambda_cavity

python -B probe_low_field_projection.py online --case large_development_0005__8l --side 128 \
  --data "$track_a_projection_case8/public" --warm "$track_a_projection_case8/public/WARM.npz" \
  --prior "$track_a_projection_case8/fh_cie_drop.npz" --out results/replayed/low_projection_8
python -B probe_low_field_projection.py score --case large_development_0005__8l --side 128 \
  --data "$track_a_projection8/dataset" --out results/replayed/low_projection_8
python -B probe_low_field_projection.py online --case large_development_0002__10l --side 160 \
  --data dataset_development --warm "$track_a_projection10/paid_warm/predictions/large_development_0002__10l__n160__compliant__fh_cie.npz" \
  --warm-key material_after_hop --prior "$track_a_projection10/shared_hop/fh_cie.npz" \
  --prior-material-key candidates --prior-field-key predicted --out results/replayed/low_projection_10
python -B probe_low_field_projection.py score --case large_development_0002__10l --side 160 \
  --data dataset_development --out results/replayed/low_projection_10
for phase in verify figures; do
  python -B probe_low_field_projection.py "$phase" --case large_development_0005__8l --side 128 \
    --data "$track_a_projection8/dataset" --out results/replayed/low_projection_8
  python -B probe_low_field_projection.py "$phase" --case large_development_0002__10l --side 160 \
    --data dataset_development --out results/replayed/low_projection_10
done
~~~

精确支撑消元允许规定测试材料的非零像素数小于粗网格总像素数。它仍逐源核验原全网格残差。可在采集输入时指定 `--reduce-to-support`，或在固定材料上同全网格九点法计费比较。

~~~text
python -B verification/verify_large_helmholtz.py --check-support --output verification/support_cpu.json
python -B benchmark_a2.py run --data dataset_development --output results/support_development --cohort development --scales 6 --sides 96 --methods helmholtz9,helmholtz9_support --rhs-chunk 12 --threads 1 --device cpu --backend scipy
~~~

频间相位诊断读取已封存的开发双臂和原细网真值。只在离线对固定材料做 33 个无损频点的正演，端点沿用原始独立发射的细网参照。频间复场和真值保持在评分侧。

~~~text
python -B audit_frequency_phase.py --data dataset_development --case large_development_0000__6l --side 96 --fixed-hop results/development_fixed_hop --out results/development_frequency_phase
python -B audit_frequency_phase.py --data dataset_development --case large_development_0000__6l --side 96 --from-sweep results/development_frequency_phase --out results/development_frequency_phase_coarse_control
python -B audit_frequency_phase.py --data dataset_development --case large_development_0001__8l --side 128 --fixed-hop results/development_8lambda_oracle_warm/cross_grid --out results/development_8lambda_oracle_phase
python -B audit_frequency_phase.py --data dataset_development --case large_development_0001__8l --side 128 --from-sweep results/development_8lambda_oracle_phase --out results/development_8lambda_oracle_phase_coarse_control
~~~

8λ 同网格诊断复用已封存的 FH-CIE 暖材料。两支都使用 128²、合规阵列及原 105 秒末频合同。细网与同网格观测保留同一复噪声方向，并配平合规训练矩阵上的相对噪声。

~~~text
python -B probe_cross_grid.py --data dataset_development --case-id large_development_0001__8l --side 128 --paid-warm results/development_8lambda_mac/predictions/large_development_0001__8l__n128__compliant__fh_cie.npz --seconds 105 --out results/development_8lambda_same_grid
~~~

若复核暖初值影响，用同一对已生成的末频观测和同一上限。开发真材料的低通只用于此诊断。它以 \(2k_{\mathrm{low}}\) 为高斯频响半幅点。另可在 50² 低频网格上按原公开训练目标审核这几个已知开发材料。

~~~text
python -B probe_cross_grid.py --data dataset_development --case-id large_development_0001__8l --side 128 --oracle-lowpass-warm --same-grid-data results/development_8lambda_same_grid/same_grid_data --seconds 105 --out results/development_8lambda_oracle_warm
python -B probe_low_warm_objective.py --data dataset_development --case-id large_development_0001__8l --side 128 --warm paid_fh=results/development_8lambda_mac/predictions/large_development_0001__8l__n128__compliant__fh_cie.npz --warm paid_fh_vl=results/development_8lambda_mac/predictions/large_development_0001__8l__n128__compliant__fh_vl_cie.npz --warm oracle=results/development_8lambda_oracle_warm/oracle_warm.npz --out results/development_8lambda_oracle_warm/LOW_OBJECTIVE.json
~~~

两个传播网格共用原低频端口。保存三项分解和全部复场，并在原低频上限内从零生成匹配候选，做可实际使用的细网重排对照。

~~~text
python -B probe_low_warm_objective.py --data dataset_development --case-id large_development_0001__8l --side 128 --out results/development_8lambda_oracle_warm/LOW_REFERENCE_50.json
python -B probe_low_warm_objective.py --data dataset_development --case-id large_development_0001__8l --side 128 --low-points-per-wavelength 52 --lift-from-side 50 --compare-coarse-ports results/development_8lambda_oracle_warm/LOW_REFERENCE_50.npz --out results/development_8lambda_oracle_warm/LOW_REFERENCE_128.json
python -B probe_low_reranking.py --data dataset_development --case-id large_development_0001__8l --side 128 --seconds 45 --prefix-seconds 25 --out results/development_8lambda_low_reranking
~~~

在同一个已付候选上用 50² 和 128² 原传播分别计算一次低频伴随更新。先核验升格的转置与材料方向导数。切向和原回溯各有独立收据，两种选出的暖材料进入同样的末频合同。

~~~text
python -B probe_low_adjoint_step.py --verify-only --out verification/low_lift_adjoint.json
python -B probe_low_adjoint_step.py --data dataset_development --paid-prefix results/development_8lambda_low_reranking --seconds 45 --out results/development_8lambda_low_adjoint
python -B probe_low_adjoint_step.py --data dataset_development --paid-prefix results/development_8lambda_low_reranking --seconds 45 --step-rule production --out results/development_8lambda_low_adjoint_production
python -B probe_low_adjoint_step.py --replay-high --data dataset_development --high-seconds 105 --out results/development_8lambda_low_adjoint_production
~~~

低频角模压缩在同一个已付材料上以相反顺序与全源求解配对。再次把原 64 发残差作为真实核验，另报投影伴随的范围和原允许材料域的数据梯度误差。

~~~text
python -B probe_source_compression.py --data dataset_development --case-id large_development_0001__8l --side 128 --material results/development_8lambda_low_adjoint_production/sealed_low_steps.npz --key fine --out results/development_8lambda_source_compression
python -B probe_low_adjoint_step.py --angular-sources --data dataset_development --paid-prefix results/development_8lambda_low_reranking --seconds 45 --out results/development_8lambda_low_adjoint_angular
python -B probe_low_adjoint_step.py --replay-high --data dataset_development --high-seconds 105 --out results/development_8lambda_low_adjoint_angular
python -B probe_source_compression.py --disk-ranks --out verification/angular_rhs_ranks.json
~~~

从零比较是否只在低频候选生成阶段限制发射角模。命令保存四个暖材料、所有已审候选的原 64 发端口和独立选点核验。末频重放的 INPUT 依次取输出目录下 `fine_full`、`fine_modal`、`coarse_full`、`coarse_modal` 四个子目录，逐个给两臂独立 105 秒。

~~~text
python -B probe_modal_drafts.py --data dataset_development --case-id large_development_0001__8l --side 128 --seconds 45 --out results/development_8lambda_modal_drafts
python -B replay_fixed_hop.py --data dataset_development --case-id large_development_0001__8l --side 128 --seconds 105 --paid-warm INPUT/LOW_ARRAYS.npz --out INPUT/high
python -B probe_modal_drafts.py --render-high --data dataset_development --case-id large_development_0001__8l --side 128 --out results/development_8lambda_modal_drafts
~~~

另用两件独立开发对象的原始双频矩阵评估形状排序。所有指标图先封存，随后评估相对于真材料半峰值轮廓的排序质量和全阈值上界。

~~~text
python -B probe_port_support.py --data dataset_development --case large_development_0000__6l:96 --case large_development_0001__8l:128 --out results/development_port_support
~~~

真实中频对照共用全源 50² 的已付暖材料。先核对原频率、阵列与顺序，再独立生成 5.25λ 的公开训练矩阵和独立复场。方向诊断从原相位扫频读同一组独立参考复场，只可离线运行。 [三路线合同](results/development_8lambda_midband/PROTOCOL_ZH.md)

~~~text
python -B probe_midband_hop.py directional --data dataset_development --paid-warm results/development_8lambda_modal_drafts/coarse_full/LOW_ARRAYS.npz --phase-arrays results/development_8lambda_oracle_phase_coarse_control/original_ports.npz --out results/development_8lambda_midband
python -B probe_midband_hop.py acquire --data dataset_development --out results/development_8lambda_midband
python -B probe_midband_hop.py replay --data dataset_development --paid-warm results/development_8lambda_modal_drafts/coarse_full/LOW_ARRAYS.npz --out results/development_8lambda_midband
python -B probe_midband_hop.py directional --finite-difference --data dataset_development --paid-warm results/development_8lambda_modal_drafts/coarse_full/LOW_ARRAYS.npz --phase-arrays results/development_8lambda_oracle_phase_coarse_control/original_ports.npz --out results/development_8lambda_midband/finite_difference
python -B probe_midband_hop.py acquire --data results/development_8lambda_same_grid/same_grid_data --same-grid-noise-from results/development_8lambda_midband --out results/development_8lambda_midband/same_grid
python -B probe_midband_hop.py replay --data results/development_8lambda_same_grid/same_grid_data --paid-warm results/development_8lambda_modal_drafts/coarse_full/LOW_ARRAYS.npz --routes direct intermediate_first --external-heldout-data dataset_development --out results/development_8lambda_midband/same_grid
python -B probe_midband_hop.py render --data dataset_development --out results/development_8lambda_midband
python -B audit_frequency_phase.py --data dataset_development --case large_development_0001__8l --side 128 --midband-replay results/development_8lambda_midband --paid-warm results/development_8lambda_modal_drafts/coarse_full/LOW_ARRAYS.npz --phase-reference results/development_8lambda_oracle_phase_coarse_control/original_ports.npz --out results/development_8lambda_real_warm_phase
~~~

## 3→10λ 内凹双腔的同暖启重放

用 Mac CPU 同一线程配置，依次生成合格复场、保存实付暖启、重放两个高频臂。离线相位扫频用同一组未见源。所用几何独立于正式主集和压力集。 [开发合同](results/development_10lambda_cavity/PROTOCOL_ZH.md)

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
track_a_case=large_development_0002__10l
track_a_dev=results/development_10lambda_cavity
python -B large_data.py generate --output dataset_development --cohort development --indices 2 --scales 10 --method helmholtz9 --device cpu --backend scipy --reduce-to-support
python -B run_a.py --data dataset_development --out "$track_a_dev/paid_warm" --panel development --indices 2 --scales 10 --sides 160 --methods fh_cie --seconds 220 --device cpu --backend scipy
python -B replay_fixed_hop.py --data dataset_development --case-id "$track_a_case" --side 160 --seconds 180 --trace-auxiliary --paid-warm "$track_a_dev/paid_warm/predictions/${track_a_case}__n160__compliant__fh_cie.npz" --out "$track_a_dev/shared_hop"
python -B audit_frequency_phase.py --data dataset_development --case "$track_a_case" --side 160 --fixed-hop "$track_a_dev/shared_hop" --out "$track_a_dev/phase"
python -B audit_hop_components.py --data dataset_development --case "$track_a_case" --side 160 --pair "$track_a_dev/shared_hop" --out "$track_a_dev/components"
python -B audit_frequency_phase.py --data dataset_development --case "$track_a_case" --side 160 --from-sweep "$track_a_dev/phase" --out "$track_a_dev/phase_coarse_reference"
~~~

若已有早期版本生成的粗真材料和端口回执，可复用原复场。程序重核案号、网格、频率、原残差、接收掩码和训练、盲源方向，只新增实际早段退出材料的四次评估。

~~~sh
python -B audit_hop_components.py --data dataset_development --case "$track_a_case" --side 160 --pair "$track_a_dev/shared_hop" --reuse-coarse "$track_a_dev/components" --out "$track_a_dev/components_with_stage_exits"
python -B audit_hop_components.py --data dataset_development --case "$track_a_case" --side 192 --out "$track_a_dev/reference_192"
~~~

## 同一双腔的起始频率对照

第一个命令在 384² 只补算 1λ，独立 3λ 复测复用原细网清场。第二个命令先封存同一 60² 空间的三条等预算路线，再离线评分及对原 10λ 端口审计。 [本组合同](results/development_10lambda_start_band/PROTOCOL_ZH.md)

~~~sh
track_a_start=results/development_10lambda_start_band
python -B probe_low_start_frequency.py acquire --data dataset_development --out "$track_a_start"
python -B probe_low_start_frequency.py replay --data dataset_development --out "$track_a_start"
python -B probe_low_start_frequency.py diagnose --data dataset_development --out "$track_a_start"
python -B probe_low_start_frequency.py truth-ray --data dataset_development --out "$track_a_start"
python -B probe_low_start_frequency.py finite-amplitude --data dataset_development --out "$track_a_start"
python -B probe_low_start_frequency.py transfer-check --data dataset_development --out "$track_a_start"
~~~

补做两频空间修正及等预算迭代。入口先用公开旧候选封存各方向与各原试点，再读取开发真值、同网格原参考及 10λ 独立发射。

~~~sh
track_a_geom=results/development_10lambda_two_band_geometry
python -B probe_two_band_geometry.py --data dataset_development --observations "$track_a_start" --out "$track_a_geom"
python -B probe_two_band_polish.py --data dataset_development --observations "$track_a_start" --out "$track_a_geom/iterative"
python -B audit_polished_high_direction.py --data dataset_development --polished "$track_a_geom/iterative" --cavity "$track_a_dev" --out "$track_a_geom/high_direction"
python -B audit_polished_high_direction.py --data dataset_development --polished "$track_a_geom/iterative" --cavity "$track_a_dev" --out "$track_a_geom/high_direction" --finite-difference
python -B audit_polished_high_direction.py --data dataset_development --polished "$track_a_geom/iterative" --cavity "$track_a_dev" --out "$track_a_geom/high_direction" --fine-control
python -B audit_polished_high_direction.py --data dataset_development --polished "$track_a_geom/iterative" --cavity "$track_a_dev" --out "$track_a_geom/high_direction" --plot-only
python -B audit_polished_high_direction.py --data dataset_development --polished "$track_a_geom/iterative" --cavity "$track_a_dev" --out "$track_a_geom/high_direction" --small-step
python -B probe_high_field_offset.py --data dataset_development --polished "$track_a_geom/iterative" --out "$track_a_geom/field_offset"
python -B probe_high_field_offset.py --data dataset_development --polished "$track_a_geom/iterative" --out "$track_a_geom/field_offset" --score-only
python -B probe_high_field_offset.py --data dataset_development --polished "$track_a_geom/iterative" --out "$track_a_geom/field_offset" --fine-tangent
python -B probe_band_discrimination.py --data dataset_development --observations "$track_a_start" --offset "$track_a_geom/field_offset" --out "$track_a_geom/field_offset/band_discrimination"
python -B probe_high_field_offset.py --data dataset_development --polished "$track_a_geom/iterative" --out "$track_a_geom/field_offset" --envelope-only
~~~

小步核验沿原离线方向比较三个网格。场偏移的两臂试验改用实际带噪训练端口生成候选，并在训练回执写入后用独立进程读取真值与未见源。细网切线入口复用原合同评估两模型的方向与非线性误差。跨频检验复用已付 10λ 端口。最后一步用同一材料阈值离线计算最大允许改变量下的 IoU 上界和 L2 下界。 [单步场偏移合同](results/development_10lambda_two_band_geometry/field_offset/PROTOCOL_ZH.md) · [跨频辨识合同](results/development_10lambda_two_band_geometry/field_offset/band_discrimination/PROTOCOL_ZH.md)

从同一实际 60² 暖图做精确对角与全曲率比较。在线预测双臂封存后才独立评分、读取真材路径以及原细网传播复核。 [低频曲率合同](results/development_10lambda_low_curvature/PROTOCOL_ZH.md)

~~~sh
track_a_curve=results/development_10lambda_low_curvature
for role in online score truth-path explain-path; do
  python -B probe_low_curvature.py "$role" --data dataset_development --observations "$track_a_start" --polished "$track_a_geom/iterative" --out "$track_a_curve"
done
python -B probe_low_curvature.py truth-path --grid 384 --data dataset_development --observations "$track_a_start" --polished "$track_a_geom/iterative" --out "$track_a_curve"
python -B probe_low_curvature.py plot --data dataset_development --observations "$track_a_start" --polished "$track_a_geom/iterative" --out "$track_a_curve"
for role in online score; do
  python -B probe_low_band_gate.py "$role" --data dataset_development --observations "$track_a_start" --polished "$track_a_geom/iterative" --out "$track_a_curve/delayed_band"
done
python -B probe_low_band_gate.py plot --data dataset_development --observations "$track_a_start" --polished "$track_a_geom/iterative" --out "$track_a_curve/delayed_band"
python -B probe_low_band_gate.py prepare-hop --data dataset_development --observations "$track_a_start" --polished "$track_a_geom/iterative" --out "$track_a_curve/delayed_band"
for phase in online score; do
  for route in one_first equal; do
    track_a_hop="$track_a_curve/delayed_band/high_hop/$route"
    python -B replay_fixed_hop.py --data dataset_development --paid-warm "$track_a_hop/WARM_160.npz" --case-id large_development_0002__10l --side 160 --out "$track_a_hop" --seconds 180 --audit-rtol 1e-8 "--$phase-only"
  done
done
~~~

依次完成两个暖图的全部末频在线轨迹，再进入独立评分。 [两暖材料的末频原合同](results/development_10lambda_low_curvature/delayed_band/high_hop/PROTOCOL_ZH.md)

末频完成后，从已有端口重新分解误差、核对全部材料候选，验证独立源和费用。细网对照为另外一次已付原正演。

~~~sh
track_a_gate="$track_a_curve/delayed_band"
for role in warm-fields candidates terminals; do
  python -B audit_delayed_high.py "$role" --data dataset_development --route "$track_a_gate" --out "$track_a_gate/high_audit" --coarse-reference "$track_a_dev/components"
done
python -B audit_delayed_high.py fine-warm --data dataset_development --route "$track_a_gate" --out "$track_a_gate/high_audit"
~~~

在两个新增的独立材料上闭合完整流程，分别保存采集、公开在线路径和封存后评分。覆盖表保持正式与开发分开。 [固定复验合同](results/development_10lambda_replication/PROTOCOL_ZH.md)

~~~sh
track_a_rep=results/development_10lambda_replication
python -B large_data.py generate --output "$track_a_rep/private_data" --cohort development --indices 3,4 --scales 10 --device cpu --method helmholtz9 --backend scipy --maxiter 320 --restart 48 --rhs-chunk 4 --reduce-to-support
for phase in acquire online score; do
  python -B replicate_one_first.py "$phase" --root "$track_a_rep"
done
python -B verification/verify_replication_candidates.py "$track_a_rep"
python -B probe_low_discrepancy_step.py online --root "$track_a_rep"
python -B probe_low_discrepancy_step.py score --root "$track_a_rep"
python -B continue_low_discrepancy.py online --root "$track_a_rep"
python -B continue_low_discrepancy.py score --root "$track_a_rep"
for phase in online score; do
  python -B continue_low_discrepancy.py "$phase" --root "$track_a_rep" \
    --resume "$track_a_rep/low_discrepancy/continuation" --seconds 210 \
    --out "$track_a_rep/low_discrepancy/continuation_210"
done
python -B continue_low_discrepancy.py figures --root "$track_a_rep" --out "$track_a_rep/low_discrepancy/continuation_210"
for phase in hop score-hop; do
  python -B continue_low_discrepancy.py "$phase" --root "$track_a_rep" \
    --out "$track_a_rep/low_discrepancy/continuation_210"
done
python -B verification/verify_replication_candidates.py "$track_a_rep" \
  --terminal-replay "$track_a_rep/low_discrepancy/continuation_210/terminal_replay"
python -B verification/verify_10lambda_scalar_support.py "$track_a_rep" \
  "$track_a_rep/low_discrepancy/continuation_210/terminal_replay"
~~~

8λ 的实机求解器回执可独立验收，并与 6λ 一起检查同族腔体的步数外推。

~~~text
python -B verification/verify_sealed_comparisons.py --scales 8 --a2 results/from_xinan_a2_8_r05/a2 --out verification/formal_a2_8_r05.json
python -B verification/verify_a2_local_symbol.py results/verified_6lambda_r05/a2 results/from_xinan_a2_8_r05/a2 --out verification/a2_stencil_symbol_through_8_r05.json
~~~

8λ 合规主组与采样组先后封存，主组可单独复核。

~~~text
python -B verification/verify_sealed_comparisons.py --scales 8 --sides 128 --panels main \
  --predictions results/from_xinan_main_8l_128_r05/inversions \
  --scores results/from_xinan_main_8l_128_r05/scores \
  --data results/from_xinan_closed_inputs_main_8l_r05/dataset \
  --out verification/formal_main_8_r05.json
~~~

两尺度正式主组分别封存后，在同一 128² 上配对 12 件暖图和结果。只用两件已经暴露的对象作固定材料交叉原正演，独立发射评分在八条复场全部写入后启动。 [交叉正演合同](results/sealed_cross_scale_warm/PROTOCOL_ZH.md)

~~~text
for phase in geometry physics heldout; do
  python -B audit_cross_scale_warm.py "$phase"
done
python -B audit_paired_endpoint_rank.py physics
python -B audit_paired_endpoint_rank.py score
for phase in prepare online score; do
  python -B probe_retained_two_lambda.py "$phase"
done
for phase in acquire online score; do
  python -B replicate_retained_two_lambda.py "$phase"
done
~~~

对既有 10λ 多环 0004 的六幅已封存材料，先沿用原 3λ 公开观测和独立发射做同一 160² 原正演。随后用固定 384² 材料补采一次真实 6.5λ，对照同一暖图的两种首窗与次窗有无虚拟吸收。采集完成后，在线脚本只接触公开 6.5/10λ 的原复场和固定暖图。评分等四条轨迹封存后才读取独立发射和真材料。 [固定合同与说明](results/development_10lambda_middle/PROTOCOL_ZH.md)

~~~text
for phase in audit-existing acquire online score audit-terminal-reference rank-terminal-reference; do
  python -B probe_ten_lambda_midband.py "$phase"
done
python -B audit_ten_lambda_nested_grid.py
python -B audit_ten_lambda_nested_grid.py --figures
python -B audit_ten_lambda_material_path.py
python -B audit_ten_lambda_material_path.py --matched-steps
python -B audit_ten_lambda_material_path.py --direction-weights
python -B audit_ten_lambda_material_path.py --figures
python -B probe_observed_ten_lambda_gradient.py online
python -B probe_observed_ten_lambda_gradient.py score
python -B probe_observed_ten_lambda_gradient.py online --half-radius
python -B probe_observed_ten_lambda_gradient.py score --half-radius
python -B probe_observed_ten_lambda_gradient.py chord
python -B probe_observed_ten_lambda_continuation.py online
python -B probe_observed_ten_lambda_continuation.py score
~~~

嵌套网格审计复用已封存的 160² 材料和原复场。实际在 320² 重算相同分片常数材料的端口，同时把已封存的 192² 面积平均真材复制到 384²，分开传播和真材投影造成的场差。 [固定材料与嵌套网格说明](results/development_10lambda_middle/NESTED_GRID_ZH.md)

最后的直线路径对照从同一份实际暖图出发，固定材料自由度，在 3λ 与 10λ 原观测上核验迈向真材的方向。运行需要前面已完成的中频封存、真材原场和嵌套网格文件。 [固定路径和权重检验说明](results/development_10lambda_middle/MATERIAL_PATH_ZH.md)

原观测单步对照仅读带噪训练数据和已封存暖图，保存全部物理试点与训练选点。续跑由共同训练目标选出的同一幅半步材料进入，共用 10λ 伴随方向、三个步幅和原高频验收。一臂另加由最初暖图和公开噪声确定的 3λ 数据项上限。评分阶段先复算原目标与实际选点，再读取真材和独立发射复场。 [原观测方向合同](results/development_10lambda_middle/OBSERVED_GRADIENTS_ZH.md) · [续跑合同](results/development_10lambda_middle/OBSERVED_CONTINUATION_ZH.md)

原始证据包统一解压时，`audit_cross_scale_warm.py` 各阶段另加 `--bundle-6 results --bundle-8 results --data-6 dataset --data-8 dataset`，从合并预测与评分定位原样本。`audit_paired_endpoint_rank.py` 各阶段另加 `--bundle-8 results --data-6 dataset --data-8 dataset`。`probe_retained_two_lambda.py` 的 `prepare` 和 `score` 两阶段另加 `--data-6 dataset --data-8 dataset`。独立开发复验使用自己的采集根和原预登记，不读取正式真材。补充证据包可直接恢复这些诊断的原复场。

正式候选核验对每幅已付原复场计算掩码训练误差，加上材料正则项后重算在线入选顺序。逐源原方程资格来自原求解回执。材料轨迹和两种接收合约的清场、带噪独立源误差沿用预登记阈值复算。
