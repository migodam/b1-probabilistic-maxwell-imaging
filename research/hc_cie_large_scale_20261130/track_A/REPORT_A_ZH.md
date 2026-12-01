# Track A　6λ–10λ 高对比二维逆散射

**成像突破主张的裁决为 No-Go。** 五个网格的 360 条采样、240 条主组反演、96 条高对比压力和 300 条同机算子对照已全部封存并独立核验。四阶轴向九点有耗 Helmholtz 预条件器取得了稳定的原方程求解和实际同机加速。现有稀疏跳频与虚拟吸收组合在冻结条件下没有新增达标材料。 [全量结果表](results/final/TABLES_A_ZH.md) · [独立核验](verification/formal_all.json) · [复现入口](REPRODUCE_A_ZH.md)

- 每个网格的六档采样恢复相同材料。跨过 \(2ka\) 后，部分条件的未见发射预测有配对改善，成功数在 6λ 两格各为 2/12，在 8λ 与 10λ 三格各为 1/12。
- 九点方法在五网格的 60/60 个材料–网格视图通过原正伴逐源残差，五点为 50/60。两法同过的配对中，各网格的九点冷正伴加速中位数在 1.05–1.60 倍之间，单件墙钟仍有反例。
- 去重后的 636 条反演中，49 条成功路径均在低频暖图时已达标。587 条失败路径的 22,776 个已付原审计候选无一通过联合材料门。峰值 \(\chi_{\max}=8,10,12,16\) 的压力组为 0/96。
- 五个主网格的 120 条跳频都改善末频未见发射预测，116 条在起始频带退化，100 条至少一项材料指标退化。8λ 和 10λ 的同材料细网复算均保留了末频预测改善。 [主组原始分数](results/score/main.csv) · [采样分数](results/score/sampling.csv) · [压力分数](results/score/contrast.csv)

## A1　角域覆盖

边长为 \(L\) 的方域采用已知包围盘 \(a=L/2\)。三档名义 \(2ka\) 为 37.70、50.27、62.83。下表为各采样对同一盘中 144 个均匀参照方向所保留的平方投影能量。采样曲线只在末端频率变化，跳频的低频掩码保持足采样。上一轮的 22.7% 对应 8λ 整方框，本轮的 25.77% 对应圆域。 [原几何数组](results/APERTURE_SPANS.json) · [PNG](results/ready_figures/figures/A1_geometric_angular_coverage.png) · [PDF](results/ready_figures/figures/A1_geometric_angular_coverage.pdf) · [Bucci–Franceschetti 自由度论文](https://doi.org/10.1109/8.29386)

|末端|12 发入射覆盖|约 0.75×2ka|约 2ka|足采样|12×24 接收覆盖|
|---|---:|---:|---:|---:|---:|
|6λ|34.35%|79.46%|98.18%|约 100%|69.76%|
|8λ|25.77%|80.72%|98.25%|约 100%|51.20%|
|10λ|20.62%|79.24%|98.16%|99.996%|41.28%|

两种均匀阵列的精确角度未必嵌套。主数据按各方案角度并集正演一次，共有通道逐元素复用同份带噪复场。主观测的标称复噪声为 6%、7.5% 或 9%。留出在各臂已见接收角和共同满环接收角分别评价，两者使用相同独立发射。已在 384² 生成首个 10λ 主对象和同尺度独立压力对象的首两种峰值。首个主对象的低、高频最大逐源原残差分别为 \(1.54\times10^{-11}\)、\(1.39\times10^{-10}\)。 [数据合同](FROZEN_A_ZH.md) · [首个 10λ 主对象原正演回执](dataset_main_m4/forward/large_main_0000__10l.json) · [生成及留出入口](large_data.py)

### 6λ、96² 首批正式采样结果

12 件材料各做六档末频采样，低频始终使用同一合规阵列和原复场。每臂上限 60 秒，末频 48×64 的 12 条预测与 A3 共用，合计 72 条封存预测全部完成独立发射原方程核验。各条轨迹只用当时已付的原目标选点。下表误差为各档 12 件材料的中位数，留出统一在同一满接收环上计算。 [原始 72 条评分](results/from_xinan_sampling_6l_96_r05/scores/sampling.csv) · [正式核验](verification/formal_sampling_6l_96_r05.json) · [成功率及 95% 区间 PNG](results/from_xinan_sampling_6l_96_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.png) · [PDF](results/from_xinan_sampling_6l_96_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.pdf)

|末频发 × 收|\(N_{Tx}/(2ka)\)|全图 L2|内部 L2|背景 L2|IoU|共同留出发射|成功 / 12|
|---|---:|---:|---:|---:|---:|---:|---:|
|12 × 24|.318|1.057|.534|.817|.277|.909|2|
|12 × 64|.318|1.069|.552|.832|.277|.741|2|
|28 × 64|.743|1.028|.539|.702|.292|.586|2|
|38 × 64|1.008|.974|.562|.511|.277|.590|2|
|42 × 64|1.114|1.014|.538|.722|.289|.584|2|
|48 × 64|1.273|.976|.582|.520|.291|.666|2|

六档恢复对象均为 0003、0005，跨过 \(2ka\) 时本批的材料恢复率没有跃迁。0003 从 12×24 到 48×64 的留出误差由 .0688 降到 .0199，材料 L2 从 .038 降到 .030。12 发固定时，多收的总体留出中位从 .909 降到 .741。固定 64 收时，最高发射数的中位留出高于 28、38 和 42 发。低频观测相同，实际进入末频的暖材料仍受时钟与前向审计影响。与 12×64 的暖材料相比，另外 60 条配对有 13 条逐像素相同，范数相对差中位 1.52%，最大 72.12%。该结果按共同预算评价整个跳频流程。 [配对、置信区间与暖材料比较](results/from_xinan_sampling_6l_96_r05/analysis/RESULTS_SUMMARY.json)

六档各有两条暖材料已经达到材料门槛，并在末频保住。其余十条暖材料与各自终点均未达标。两条正式足采样跳频臂也分别是两条保住、零条新增。该批的末频细化在正确暖材料上降低了误差，12 个对象中尚无一个从不合格暖材料跨过门槛。 [同阈值进入与退出的逐件核对](verification/warm_recovery_6l_96_r05.json)

### 6λ、128² 的六档采样复核

同一 12 件材料共享含低频暖启的 95 秒总限额，六档均为 2/12，且每档都是 0003 和 0005。两网格的 144 条采样预测均有独立 16 发原方程核验。成功率在 \(N_{Tx}/(2ka)=.318\) 至 \(1.273\) 的已测档位上维持 2/12，比例的 95% 区间约 .02–.48。128² 在 12×24、12×64、28×64、48×64 的共同留出中位数分别为 .899、.720、.564、.610。更多端口改善了场预测的部分配对，材料成功集合在这批 6λ 测量中保持相同。 [全部采样原始评分](results/verified_6lambda_r05/scores/sampling.csv) · [两网格采样曲线 PNG](results/verified_6lambda_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.png) · [PDF](results/verified_6lambda_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.pdf)

### 8λ、128² 的六档正式核验

12 件独立材料各做六档末频观测。每条反演共给 115 秒，低频沿用同一份合规带噪场。72 条预测的 16 个未见发射均通过原方程要求。六个档位的材料成功均为 1/12，各自的精确二项 95% 区间为 .002–.385，唯一成功材料始终为 0003。下表的连续指标取每档 12 件中位数。 [封存原评分](results/verified_8lambda_r05/scores/sampling.csv) · [覆盖与成功率 PNG](results/verified_8lambda_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.png) · [PDF](results/verified_8lambda_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.pdf)

|末频发 × 收|\(N_{Tx}/(2ka)\)|全图 L2|内部 L2|背景 L2|IoU|共同留出发射|成功 / 12|
|---|---:|---:|---:|---:|---:|---:|---:|
|12 × 24|.239|.992|.593|.404|.139|1.033|1|
|12 × 72|.239|.982|.605|.404|.145|.798|1|
|38 × 72|.756|.967|.652|.209|.072|.660|1|
|50 × 72|.995|.967|.770|.071|.016|.649|1|
|56 × 72|1.114|.967|.769|.070|.016|.681|1|
|64 × 72|1.273|.964|.768|.072|.015|.661|1|

固定 72 收，64 发相对 12 发在 12/12 件都降低了共同留出复场误差，逐材料平均降 .0955，配对重采样 95% 区间为 .0609–.1320。0003 在 12×24 和 64×72 的共同留出误差为 .1104 和 .0297，同时 IoU 从 .972 升至 .984。它在六档的低频暖图上已达标。相对于 12 发满接收环的基准暖图，其他五档的 60 个配对有 47 幅暖图逐像素相同，最大相对差 2.98%。该预算下，足采样改善了原场预测，成功集合仍只包括既有正确暖图。 [配对统计与暖图核验](results/verified_8lambda_r05/analysis/RESULTS_SUMMARY.json)

8λ 主表与采样表重合 12 条足采样 FH-VL-CIE，合计 108 条不同轨迹和 4,926 个已付原候选。七条成功轨迹在低频暖启时已达材料门。其余 101 条轨迹共含 4,632 个已付原候选，全部未达材料门。独立复算的原目标最大差为 \(4.89\times10^{-15}\)。 [正式 A1、A2、A3 核验](verification/formal_8lambda_r05.json) · [去重后的逐轨迹统计](results/verified_8lambda_r05/analysis/RESULTS_SUMMARY.json)

### 10λ、160² 的六档正式核验

12 件原材料各做六档末频观测，共同限额 170 秒。72 次反演全部通过独立 16 发的原方程资格。复算 2,797 个已付候选的原训练目标，最大绝对差 \(6.77\times10^{-15}\)。六档均恢复 0003，成功率同为 1/12，95% 精确二项区间 .002–.385。它在六档的 3λ 暖图上已达标，暖图 L2 .030、IoU .980。 [原采样回执复算](verification/formal_sampling_10l_160_r05.json) · [原评分 CSV](results/from_xinan_sampling_10l_160_r05/scores/sampling.csv)

|末频发 × 收|\(N_{Tx}/(2ka)\)|全图 L2|内部 L2|背景 L2|IoU|共同留出发射|成功 / 12|
|---|---:|---:|---:|---:|---:|---:|---:|
|12 × 24|.191|1.139|.643|.962|.168|1.176|1|
|12 × 96|.191|1.037|.744|.517|.038|.882|1|
|47 × 96|.748|.975|.969|.045|0|.759|1|
|63 × 96|1.003|.974|.973|.039|0|.767|1|
|70 × 96|1.114|.973|.972|.041|0|.766|1|
|72 × 96|1.146|.972|.971|.039|0|.766|1|

固定 12 发，加满 96 收在 12/12 件降低共同留出误差，逐件平均降 .2211。固定 96 收，72 发比 12 发改善 10/12 件，逐件平均降 .1343，按材料重采样的 95% 区间为 .0728–.1998。47 发档的共同留出中位数最低。对 0003，12×24 与 72×96 的共同留出分别为 .1027 与 .0302。其他五档与 12 发满接收环相比，60 个暖图配对中 50 幅逐像素相同，最大相对差 3.55%。这批跨过 \(2ka\) 的采样改善了大量场预测，六档恢复集合相同。 [暖图与配对汇总](results/from_xinan_sampling_10l_160_r05/analysis/RESULTS_SUMMARY.json) · [PNG](results/from_xinan_sampling_10l_160_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.png) · [PDF](results/from_xinan_sampling_10l_160_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.pdf)

10λ／160² 的主组和采样共用 12 条足采样反演，去重后有 108 条轨迹，7 条成功轨迹均在暖图首次达标，另 101 条轨迹的 3,841 个已付候选中没有材料达标。 [10λ／160² 去重轨迹](results/verified_10lambda_160_r05/analysis/RESULTS_SUMMARY.json)

### 10λ、192² 的六档正式核验

192² 沿用同一批 384² 原复场，220 秒共同限额，72 个原预测各 16 个独立发射均通过。10λ 两网格的 144 条采样复查共涵盖 5,452 个已付候选。六档 192² 结果依然只恢复同一件 0003，它的 3λ 暖图已有全图 L2 .0302、IoU .9809。 [两网格独立核验](verification/formal_10lambda_r05.json) · [192² 原评分](results/from_xinan_sampling_10l_192_r05/scores/sampling.csv)

|末频发 × 收|\(N_{Tx}/(2ka)\)|全图 L2|内部 L2|背景 L2|IoU|共同留出发射|成功 / 12|
|---|---:|---:|---:|---:|---:|---:|---:|
|12 × 24|.191|1.138|.640|.973|.168|1.171|1|
|12 × 96|.191|1.032|.748|.518|.039|.882|1|
|47 × 96|.748|.976|.971|.045|0|.765|1|
|63 × 96|1.003|.975|.974|.039|0|.790|1|
|70 × 96|1.114|.973|.972|.039|0|.770|1|
|72 × 96|1.146|.973|.972|.036|0|.785|1|

固定 12 发，加满接收环使 12/12 件改善场预测，平均降 .2329。固定 96 收，72 发相对 12 发改善 11/12 件，平均降 .1197，按材料重采样 95% 区间为 .0605–.1946。60 个相对 12 发满收环的暖图配对中有 50 个逐像素相同，最大相对差 1.93%。在五个网格各自跨越 \(2ka\) 的已测范围内，材料成功率保持各网格的常数。 [配对和暖图统计](results/from_xinan_sampling_10l_192_r05/analysis/RESULTS_SUMMARY.json) · [两网格采样曲线 PNG](results/verified_10lambda_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.png) · [PDF](results/verified_10lambda_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.pdf)

五格采样共有 360 条，合规主组共有 240 条，两组共用 60 条。去重后的 540 条轨迹来自同一组 12 件独立材料。原目标复算覆盖 22,383 个已付候选。49 条成功轨迹均从已达标暖图起步，另 491 条轨迹的 20,393 个已付候选均未过三项材料门。已付候选池内重排所能新增恢复的上界为 0。 [合并核验](verification/formal_main_sampling_r05.json) · [逐路径统计](results/verified_main_sampling_r05/analysis/RESULTS_SUMMARY.json) · [完整表](results/verified_main_sampling_r05/analysis/TABLES_A_ZH.md) · [五格采样曲线 PNG](results/verified_main_sampling_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.png) · [PDF](results/verified_main_sampling_r05/analysis/figures/A1_sampling_fh_vl_cie_by_grid.pdf)

## A2　一次稀疏因子服务全源及伴随

原盘元方程 \(A=I-XG_0\) 的前向和 \(A^H\) 的伴随均重算原残差。有耗 Helmholtz 只作预条件，\(M^{-1}=L_0L_m^{-1}\) 的四阶轴向九点来自 \(D_2-(h^2/12)D_2^2\)。实对比下 \(L_m\) 复对称，伴随用共轭关系复用同一次 cuDSS 数值分解。 [cuDSS 多右端实现](cudss_factor.py)

60 个材料–网格视图同机各做五种算子。逐源正伴同时合格的数量为九点 60/60、五点 50/60、无预条件 FFT-BiCGSTAB 3/60、周期 GMRES 0/60、稠密 LU 12/60。稠密 LU 余 48 个视图受到显存上限，保留预算与估算。紧接同一因子的重复正伴费用、失败耗时和显存均见原账本。 [五网格原计费合并表](results/verified_main_sampling_r05/analysis/TABLES_A_ZH.md)

XINAN RTX 4060 已执行 cuDSS 0.4 的复矩阵数值因子及 GPU 右端应用。16² 显式原矩阵检查中，九点的前向与伴随均花 22 次内步，最大逐源原残差 \(2.88\times10^{-10}\) 和 \(6.53\times10^{-10}\)。五点均花 28 次，误差 \(6.74\times10^{-10}\) 和 \(1.00\times10^{-9}\)。两方案的因子各构造一次。完整大网格使用 48、64、72 发射源，在 96²–192² 上与生产周期左预条件、无预条件 BiCGSTAB 及稠密 LU 配对测量。 [GPU 原回执](verification/verify_large_helmholtz_cuda.json) · [基准代码](benchmark_a2.py) · [NVIDIA 多右端接口](https://docs.nvidia.com/cuda/cudss/)

独立核验把同一 16² 小核的严格支撑消元移到 RTX 4060，Krylov 行数从 256 降为 171。cuDSS 对同一材料共用一次稀疏 LU，物理正演、伴随与任意正演右端的最大原方程残差依次为 \(2.88,3.71,3.86\) 乘 \(10^{-10}\)。这一回执用于原方程核验。正式同机 96²、48 发开发校准的九点冷前向加伴随实测为 1.758 秒，两个方向各 48 个原右端通过，最大内步均为 20。由该机时冻结的五档反演限额依次为 60、95、115、170、220 秒，对应 6λ/96²、6λ/128²、8λ/128²、10λ/160²、10λ/192²。 [CUDA 支撑消元回执](verification/verify_large_helmholtz_cuda_support.json) · [同机开发校准](verification/xinan_r05_large_development_0000__6l__96sq__48rhs__helmholtz9.json) · [冻结墙钟](BUDGET_A.json)

### 6λ 正式同机对照

RTX 4060 上，12 件材料在 96² 和 128² 均用同一合规的 48 发、64 收阵列，材料冻结峰值为 3.15–7.85。每个网格各有 12 个固定材料，每个材料用五种方法分别解 48 个原前向与 48 个原伴随右端。全部右端的相对残差均须不超过 \(10^{-8}\) 才将该次配对计为合格。冷墙钟包括各方法的数据搬运、算子和因子准备、前向、伴随及原方程残差检查。预先共享的主机输入准备单列于原始记录。热墙钟保留原因子并从相同的零迭代状态再解一次。表中冷、热秒数是合格配对的中位数，步数是每次最慢源步数的中位数。 [原始 120 条记录](results/from_xinan_a2_6_r05/a2/rows) · [配对汇总](results/from_xinan_a2_6_r05/a2/A2_SUMMARY.json) · [求解费用与残差 PNG](results/from_xinan_a2_6_r05/analysis/figures/A2_solve_cost_residual_01.png) · [PDF](results/from_xinan_a2_6_r05/analysis/figures/A2_solve_cost_residual_01.pdf)

|网格|方法|合格配对|冷墙钟（秒）|热墙钟（秒）|前向 / 伴随步数|PyTorch 峰值（MiB）|cuDSS 峰值估计（MiB）|
|---|---|---:|---:|---:|---:|---:|---:|
|96²|九点|12/12|1.580|1.317|18 / 20|408.3|28.6|
|96²|五点|12/12|2.189|1.972|32 / 32|640.7|12.6|
|96²|周期左预条件 GMRES|0/12|—|—|—|615.9|—|
|96²|FFT-BiCGSTAB|1/12|2.953|2.925|92 / 104|188.8|—|
|96²|稠密 LU|12/12|10.290|.469|0 / 0|2,601.7|—|
|128²|九点|12/12|2.354|1.704|16 / 16|430.4|49.3|
|128²|五点|12/12|2.334|2.046|22 / 24|427.5|21.2|
|128²|周期左预条件 GMRES|0/12|—|—|—|633.2|—|
|128²|FFT-BiCGSTAB|1/12|3.224|3.219|96 / 108|322.3|—|
|128²|稠密 LU|0/12 可运行|—|—|—|—|—|

96² 九点相对五点的逐材料冷加速中位数为 1.38 倍，12 件中 11 件较快。相对稠密冷启动的中位数比值为 6.52，12 件均较快。稠密因子若能长期复用，热配对中位数 .469 秒，在本档快于两种稀疏法。128² 五点和九点的总体冷中位数均约 2.35 秒，九点逐材料冷加速中位数为 1.05 倍，12 件中 8 件较快。九点的热墙钟较低，建因子中位数由五点的 .287 秒升至 .466 秒。128² 稠密的估算峰值 8.06 GiB，试验前设备可用 6.86 GiB，按冻结条件记为不可运行。PyTorch 列为各组实测分配的最大值，cuDSS 列是单独记录的库端峰值估计。 [逐材料合格速度比](results/from_xinan_a2_6_r05/a2/A2_SUMMARY.json)

对两法均通过的这 12 件材料重采样，96² 与 128² 的五点对九点冷加速中位数的 95% 区间分别为 1.10–1.99 倍和 .85–1.27 倍。稠密相对九点的 96² 区间为 5.25–7.44 倍。原 FFT 方程、材料、发收索引、伴随右端种子和设备完全相同的求解才参与速度配对。 [按网格及方法的计时分布](results/from_xinan_a2_6_r05/analysis/RESULTS_SUMMARY.json)

这批封存证据逐项核验了 24 个材料网格组合的全部 120 个方法回执。共 62 条正伴随配对合格，46 条已运行但有原右端未过门槛，12 条为 128² 稠密容量不可运行。 [封存核验](verification/formal_a2_6_r05.json)

96² 内凹腔体 0002 的离散峰值约 7.42，五点最慢源前向和伴随用 180/176 步，九点用 32/32 步，冷墙钟由 11.12 秒降至 2.47 秒。相同材料在 128² 为 48/44 对 24/24 步，冷墙钟由 4.74 秒降至 2.96 秒。在 128² 的低峰值多环 0000 上，两种法均用 16/16 步，五点冷墙钟 1.76 秒，九点 2.47 秒。五点和九点在这些实例的全部正、伴随源都通过原方程阈值。 [内凹腔体与多环逐源原始记录](results/from_xinan_a2_6_r05/a2/rows)

周期左预条件在两个网格均达到 192 步，任何一个前向或伴随源都未通过阈值，两个网格的尝试冷墙钟中位数分别为 7.910、10.798 秒。FFT-BiCGSTAB 在两个网格都仅同一件材料的配对合格，全部尝试的冷墙钟中位数为 5.654、5.941 秒。五点和九点在每个固定材料上各做一次数值稀疏分解，均供全部 48 个源的前向、伴随及热重复。该组给出 6λ 下的求解费用和资格，正式反演的独立材料评分见下方 A3。 [原方程逐源残差与尝试开销](results/from_xinan_a2_6_r05/a2/rows)

#### 一次建因子后连续付两对正演与伴随

首对的冷墙钟由建立时间 (S) 和合格求解时间 (P) 组成。实际记录的两对累计为 (S+P+W)，其中 (W) 是共用同一因子、同一批右端、清零初值后的唯一热重复。每件材料的九点冷节省为 (P_5-P_9-(S_9-S_5))。两对都以原方程逐源合格为分母。

| 网格 | 九点额外建立秒 | 首对九点节省秒 | 九点冷较快件数 | 两对累计加速中位数 | 两对九点较快件数 |
|---|---:|---:|---:|---:|---:|
| 96² | .084 | .678 | 11/12 | 1.432× | 12/12 |
| 128² | .187 | .295 | 8/12 | 1.128× | 8/12 |

每列分别取逐材料配对的中位数。两种稀疏法都共享因子，上表的收益来自少付的正伴求解时间抵过额外建立开销。96² 稠密在 12 件中每一件的热对都比九点快。包含建立开销，两对累计仍在 12/12 件上慢于九点，配对加速中位数为 3.714 倍。稠密的数值分解计时包含矩阵组装，128² 稠密的 8.06 GiB 预计占用超过约 5.14 GiB 的实验预算。换频率、换材料或换网格需新建数值因子，累积比较限于本次实际付过的两对。 [逐件同机计时分解](verification/factor_reuse_6l_r05.json) · [成本平衡 PNG](results/ready_figures/A2_sparse_setup_and_pair_savings.png) · [PDF](results/ready_figures/A2_sparse_setup_and_pair_savings.pdf)

### 8λ、128² 正式同机对照

12 件材料均采用 64 发和 72 收。每件、每法都保留原前向及伴随的逐源残差。九点法的 12 件全部通过，每件两个方向各 64 源，原相对残差最大为 \(9.23\times10^{-9}\)。五点通过 9 件，FFT-BiCGSTAB 通过 1 件，周期 GMRES 通过 0 件。稠密 LU 的 12 条内存不可运行记录均保留。 [60 条的独立合同核验](verification/formal_a2_8_r05.json) · [原回执](results/from_xinan_a2_8_r05/a2/rows)

|求解器|合格件数 / 总数|合格冷正伴中位秒|合格热正伴中位秒|最大逐源正／伴步数的中位数|
|---|---:|---:|---:|---:|
|九点 GMRES|12/12|3.734|3.129|22 / 22|
|五点 GMRES|9/12|5.256|4.434|36 / 36|
|FFT-BiCGSTAB|1/12|9.889|9.845|140 / 168|
|周期 GMRES|0/12|—|—|—|
|稠密 LU|0/12，均不可运行|—|—|—|

在五、九点同时合格的九件上，九点首对冷墙钟的配对中位加速为 1.53 倍，七件较快。共享同一次因子再做一个热正伴对后，累计配对中位加速为 1.59 倍，九件均较快。九点额外建立时间的配对中位为 .170 秒。两种稀疏法的 PyTorch 峰值与 cuDSS 估计峰值单列存档。 [逐件匹配汇总](results/from_xinan_a2_8_r05/analysis/RESULTS_SUMMARY.json) · [费用残差 PNG](results/from_xinan_a2_8_r05/analysis/figures/A2_solve_cost_residual_01.png) · [PDF](results/from_xinan_a2_8_r05/analysis/figures/A2_solve_cost_residual_01.pdf)

### 10λ、160² 和 192² 正式同机对照

RTX 4060 对同一 12 件材料、72 发×96 收阵列做了两个网格的五法配对。120 条原始记录独立核验，九点在两个网格各 12/12 件的 72 个前向和 72 个伴随右端全部通过，最大逐源相对残差 \(9.991\times10^{-9}\)。五点各通过 8 件和 9 件。两种未通过的迭代参照在每格各保留 12 条实际失败记录。每格的 12 条稠密 LU 均因预估内存超出实机预算记为不可运行。首件的稠密峰值估算为 19.63、40.64 GiB，对照当时设备空闲约 6.86 GiB。 [120 条合同核验](verification/formal_a2_10_r05.json) · [原始计时与内存](results/from_xinan_a2_10_r05/a2/rows)

|网格|方法|合格件数|冷／热中位秒|最大逐源正／伴步数的中位数|PyTorch 峰值 MiB|cuDSS 估计 MiB|
|---|---|---:|---:|---:|---:|---:|
|160²|九点 GMRES|12/12|7.946／6.889|26／28|727.9|80.1|
|160²|五点 GMRES|8/12|8.751／8.357|40／40|693.2|32.4|
|192²|九点 GMRES|12/12|10.225／9.219|20／22|495.4|114.3|
|192²|五点 GMRES|9/12|11.132／10.726|32／36|701.1|46.7|

在两法同时物理合格的同件配对上，九点相对五点的冷墙钟中位加速分别为 1.60 倍和 1.20 倍。九点在 160² 的 8 个配对中有 6 个更快，192² 的 9 个配对中有 6 个更快。10λ 的 FFT-BiCGSTAB 和周期左预条件 GMRES 在两个网格均无完整合格正伴对。6、8、10λ 的 A2 回执现已共核验 300 条。 [五法完整表](results/from_xinan_a2_10_r05/analysis/TABLES_A_ZH.md) · [成本与原残差 PNG](results/from_xinan_a2_10_r05/analysis/figures/A2_solve_cost_residual_01.png) · [PDF](results/from_xinan_a2_10_r05/analysis/figures/A2_solve_cost_residual_01.pdf)

#### 均匀内区的色散核验

取正方格步长 \(h\)，等面积盘半径 \(r=h/\sqrt\pi\)，像素因子 \(c=2J_1(kr)/(kr)\)。把辅助算子的内区实波数写为 \(q^2=k^2(1+c\chi)-L^{-2}\)，保留辅助算子原来的损耗项。令 \(u_j=\sin^2(qhe_j/2)\)，其中 \(e_j\) 是传播单位方向的分量。五点和九点的正拉普拉斯符号分别为 \(4\sum_j u_j/h^2\) 和 \(4\sum_j(u_j+u_j^2/3)/h^2\)。在实际稀疏矩阵的内部行作用平面波，解析与数值符号的最大相对差为 \(2.65\times10^{-13}\)。 [模板实现](large_helmholtz.py) · [谱符号回执](verification/helmholtz_dispersion_6l.json)

以腔体 0002 的离散峰值代入均匀内区，96² 每内部波长约 5.53 格。沿轴向的拉普拉斯符号低估从五点的 10.31% 降到九点的 1.65%，沿 45° 从 5.27% 降到 .44%。128² 每内部波长约 7.36 格，轴向低估分别为 5.92% 和 .55%。更高峰值的 0007 在 96² 的局部色散差也大，但五点和九点的正、伴随最大步数之和之比为 1.38，腔体 0002 为 5.56。局部符号只覆盖均匀内区。实际 GMRES 仍依赖材料界面、腔体反馈和算子的非正规性，墙钟还取决于因子存储及求解。 [矩阵平面波复核代码](verification/verify_a2_local_symbol.py)

根据已完成的 6λ 对照作一项可否证的外推。在每背景波长均为 16 格的 8λ/128² 和 10λ/160²，同族高峰腔体 0002 的五点对九点最大步数和之比，应均高于低峰腔体 0010。任一网格的持平或反序将否证这项外推。达到步数上限的行保留实际上限和两向合格数，无法运行者单列。外推只读取已付求解器回执。 [预先固定的后续计算](verification/verify_a2_local_symbol.py)

8λ、128² 的已观察步数支持这个排序。高峰腔体 0002 的五点前向与伴随各到 192 步，两个方向均无源合格。九点各 44 步，全部 64+64 源合格，截断步数比为 4.36。低峰腔体 0010 两法均合格，五点 52/52 步、九点 24/24 步，比值为 2.17。10λ、160² 的冻结统计出现反序。高峰 0002 的五点每方向到 192 步、零源合格，九点各用 92 步全部合格，已观察步数比 2.09。低峰 0010 两法均合格，五点 96/96、九点 24/28，步数比 3.69。此前对已观察步数比的外推在 10λ 失效，高峰五点的真实通过步数遭截尾。 [至 10λ 原回执的模板复核](verification/a2_stencil_symbol_through_10_r05.json)

附加对照利用已知测试材料的严格非零支撑来缩小 GMRES 向量。原 FFT、稀疏 LU 及最后的逐源残差依然覆盖全域。对任意前向右端，空气区电流必须复制该处右端。原伴随的空气区由支撑上的伴随量恢复。在 16² 显式矩阵中，限制后普通正演、伴随和含非零空气区的任意前向右端均通过校验，最大原相对残差为 \(3.86\times10^{-10}\)。6λ、96²、48 源的 Mac 开发实测，Krylov 行数从 9,216 降为 1,903，冷正演和伴随合计从 14.94 秒降到 10.33 秒，共同因子的热配对由 14.11 秒降到 9.85 秒，均符合 \(10^{-8}\) 原残差。该 CPU 对照针对求解器，正式 XINAN 计时保持原五臂。 [Astra 推导](ASTRA_SUPPORT_SOLVE_ZH.md) · [数值核验](verification/verify_large_helmholtz_support_cpu.json) · [配对机时](results/a2_development_support_mac/rows)

Mac 上首个 10λ、192²、72 源固定材料的完整对照如下。两种全网格稀疏法各建一次 LU。九点将最大逐源步数从 24 降至 20，LU 存储却从 344 万增至 938 万非零量，合计时间高于五点。支撑消元将九点 Krylov 基底由 36,864 行缩至 6,885 行，同批 8 源，净减少前向和伴随合计墙钟 32%。计算期间 Mac 也在采集其他对象的复场，纯 GPU 正式组将单独比较。 [10λ 正伴原始回执](results/a2_10lambda_192_supported_mac/rows) · [数值汇总](results/a2_10lambda_192_supported_mac/A2_SUMMARY.json) · [费用与原残差 PNG](results/a2_10lambda_192_supported_mac/analysis/figures/A2_solve_cost_residual_01.png) · [PDF](results/a2_10lambda_192_supported_mac/analysis/figures/A2_solve_cost_residual_01.pdf)

|同一固定材料|冷墙钟（秒）|合格前向 / 伴随源数|最大前向 / 伴随步数|
|---|---:|---:|---:|
|九点支撑消元|64.25|72 / 72|20 / 16|
|五点|79.23|72 / 72|24 / 24|
|全网格九点|94.40|72 / 72|20 / 20|
|周期左预条件 GMRES|150.76 触及上限|0 / 0|192 / 0|
|无预条件 FFT-BiCGSTAB|150.48 触及上限|0 / 0|192 / 0|
|稠密 LU|预计峰值 43.64 GB|超出 24 GiB 物理内存|—|

## A3　6λ、96² 首批正式结果

用 256² 细网产生的原带噪双频观测，在 RTX 4060 上为每臂给 60 秒，末频均为 48 发、64 收。第一批 12 件独立材料的 48 条预测已完成原训练审计，离线用额外 16 个发射检查同一原 Maxwell 方程。四个方法的留出解逐源均合格。表内误差和费用为该 12 件的中位数。恢复同时要求全图 L2≤.50、内部 L2≤.50、IoU≥.70。封存核验用从 XINAN 拉回的原采集复场逐一复算材料和留出分数，并检查了按时可用候选的原训练最小值。 [封存后的 48 条实分](results/from_xinan_main_6l_96_r05/scores/main.csv) · [原始反演回执](results/from_xinan_main_6l_96_r05/inversions/receipts) · [选点和独立评分的原始证据核验](verification/formal_main_6l_96_r05.json)

|方法|全图 L2|内部 L2|背景 L2|IoU|未见发射|成功 / 12|L2>1.5|墙钟（秒）|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Soft-CIE|.965|.863|.357|.019|.351|0|0|51.76|
|VL-CIE|.949|.906|.295|.007|.373|0|0|55.04|
|FH-CIE|.975|.565|.356|.289|.746|2|1|55.67|
|FH-VL-CIE|.976|.582|.520|.291|.666|2|1|54.85|

两种跳频均恢复了 0003 非均匀体与 0005 Austria 类目标。0003 的两个低频暖材料已达到 L2 .045 和 IoU .957，跳频后均约 .030 和 .964。0005 的暖材料约 .310 和 .804，末频终点约 .270、.267 和 .833、.836。正例支持额外低频测量配合稀疏跳频，当前批次两臂的成功对象相同。相对 FH-CIE，FH-VL-CIE 的 12 件配对全图 L2 变化中位数为 −.0003，IoU 变化中位数为 0。末频留出误差变化中位数为 −.0008，逐件范围 −.111 至 +.013。 [配对及暖材料统计](results/from_xinan_main_6l_96_r05/analysis/RESULTS_SUMMARY.json) · [0003 正例 PNG](results/from_xinan_main_6l_96_r05/analysis/figures/A3_material_first_recovery_large_main_0003__6l_n96.png) · [PDF](results/from_xinan_main_6l_96_r05/analysis/figures/A3_material_first_recovery_large_main_0003__6l_n96.pdf)

腔体 0010 在低频暖启就落入高材料误差，L2 为 1.561。两条跳频终点分别为 1.548、1.517，IoU 约 .26，末频未见发射误差约 .75。该失败出现在峰值约 4.00，峰值大小本身不足以解释是否恢复。单频在本批有较低的中位留出误差，材料重叠仅约 .01–.02。 [0010 反例 PNG](results/from_xinan_main_6l_96_r05/analysis/figures/A3_material_largest_FHVL_runaway_large_main_0010__6l_n96.png) · [PDF](results/from_xinan_main_6l_96_r05/analysis/figures/A3_material_largest_FHVL_runaway_large_main_0010__6l_n96.pdf) · [材料和留出曲线](results/from_xinan_main_6l_96_r05/analysis/figures/A3_main_material_and_heldout.pdf)

|方法|CPU 秒|CUDA 两端事件秒|二维 FFT 次数|LU 次数|GMRES 外层步数|
|---|---:|---:|---:|---:|---:|
|Soft-CIE|47.98|51.77|754,817|41|1,574|
|VL-CIE|51.20|55.05|765,307|46|1,720|
|FH-CIE|51.48|55.68|1,361,457|55|1,722|
|FH-VL-CIE|50.85|54.85|1,351,047|55|1,668|

以上费用为在线合计的各列中位数。CUDA 两端事件时间包含管线等待，逐源 Arnoldi 作用数、最终存盘与离线留出审计费用各有自己的字段。 [完整费用 CSV](results/from_xinan_main_6l_96_r05/scores/main.csv)

## A3　6λ、128² 正式复核

同一 12 件材料和 256² 原带噪复场，末频仍用 48 发、64 收。四个方法共用 95 秒限额，封存 48 条预测。全部在线选点通过已付原训练目标核验，独立 16 发的 48 次复算逐源合格。与 96² 配对时，分辨率和限额都增加。 [48 条原始评分](results/from_xinan_main_6l_128_r05/scores/main.csv) · [封存核验](verification/formal_main_6l_128_r05.json) · [含 CUDA、FFT、LU、GMRES 的结果表](results/from_xinan_main_6l_128_r05/analysis/TABLES_A_ZH.md)

|方法|全图 L2|内部 L2|背景 L2|IoU|未见发射|成功 / 12|L2>1.5|墙钟 秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Soft-CIE|.966|.867|.354|.020|.346|0|0|81.13|
|VL-CIE|.956|.907|.305|.009|.369|0|0|85.65|
|FH-CIE|.975|.582|.371|.287|.630|2|1|87.62|
|FH-VL-CIE|.976|.560|.538|.283|.610|2|2|87.97|

两个跳频方法均只恢复在入高频前已过门槛的 0003、0005。0003 的 L2 从暖启 .045 降至 .024，IoU 从 .959 升至 .972–.973。0005 的 L2 从 .322 降至 .277–.278，IoU 从 .795 升至 .832–.835。两种方法各有十件从暖启到终点都未达标。 [逐件暖启动转移与配对](results/from_xinan_main_6l_128_r05/analysis/RESULTS_SUMMARY.json) · [0003 同色标 PNG](results/from_xinan_main_6l_128_r05/analysis/figures/A3_material_first_recovery_large_main_0003__6l_n128.png) · [PDF](results/from_xinan_main_6l_128_r05/analysis/figures/A3_material_first_recovery_large_main_0003__6l_n128.pdf)

FH-VL-CIE 的末频留出在 12 件中改善 9 件，逐件平均改善 .027，按对象重采样的 95% 区间 .005–.057。0011 把留出从 .867 减到 .712，同时将材料 L2 从 .979 推到 1.738，出现环状过冲。两条路径采用同一低频合同，四件的实际暖材料完全相同，12 件的暖材料差异中位数为 1.09%，0011 为 1.69%。该配对给出等时间算法结果，固定同一材料起点的机制另由开发重放检验。 [0011 反例 PNG](results/from_xinan_main_6l_128_r05/analysis/figures/A3_material_largest_FHVL_runaway_large_main_0011__6l_n128.png) · [PDF](results/from_xinan_main_6l_128_r05/analysis/figures/A3_material_largest_FHVL_runaway_large_main_0011__6l_n128.pdf)

两网格的四组跳频记录均可直接用首次高频训练目标比较暖材料与空气。各组 3 件暖材料优于空气，其中 2 件终点达标。其余 9 件均失败，已有的五条失控记录也都在这组。四组重复使用同一批 12 件材料。这是用公开量复核的入盆诊断。对 8λ 与 10λ 保持同一空气分界，任一暖材料目标不优于空气而终点通过材料门槛，即推翻这一批观察到的必要性外推。 [6λ 原候选逐件比较](verification/warm_public_air_6l_r05.json)

### 6λ 首次达到材料门槛的实际墙钟

合并两网格的正式四臂和两网格六档采样，去掉两面板共用的 24 条运行，余 216 条，对应 12 个独立材料。盲评与原审计回执逐个对齐了 9,498 个候选。188 条终点失败的运行共付了 8,327 个候选，其中达标数为零。28 条成功运行的第一个达标候选都来自低频暖材料。离线逐个搜索已付候选和按原高频训练目标选点所得的成功运行完全相同。这一判断覆盖到截止前通过原波动方程审计、写入候选池的材料。

用保存的候选复场、原带噪测量、端口掩码和材料数组独立重算这批候选的训练误差与正则化目标。A3 和 A1 分别复核 3,853 和 6,397 个候选，含两面板共用的 752 个候选。与 GPU 回执比，最大目标差 \(4.33\times10^{-15}\)，最大相对训练误差差 \(3.55\times10^{-15}\)。逐源原方程资格用原求解回执核对。 [6λ 原目标逐候选核验](verification/formal_6lambda_port_replay_r05.json)

在合规阵列下，96² 的两条跳频臂分别在 18.50 和 18.33 秒达到 2/12，128² 分别在 23.25 和 22.99 秒达到 2/12。两种单频臂保持 0/12。时间曲线在记录的每一次审计完成后复算当前原目标最小值，标记当时能交付哪一幅图。短时点来自原 60/95 秒调度轨迹。 [去重后的审计分母及图表](results/verified_6lambda_r05/analysis/RESULTS_SUMMARY.json) · [墙钟曲线 PNG](results/verified_6lambda_r05/analysis/figures/A3_recovery_over_paid_time.png) · [PDF](results/verified_6lambda_r05/analysis/figures/A3_recovery_over_paid_time.pdf)

## A3　8λ、128² 正式合规主组

12 件材料、256² 原带噪双频测量、末频 64 发×72 收。四臂每次共用 115 秒上限，48 条选中解和各自独立 16 发的原 Maxwell 留出解全部合格。独立重算 1,913 个按时入池候选的掩码训练误差和目标，最坏绝对差分别 \(3.55\times10^{-15}\) 和 \(4.88\times10^{-15}\)。表内费用和误差为 12 件中位数。 [原始 48 条评分](results/from_xinan_main_8l_128_r05/scores/main.csv) · [逐源与逐候选复核](verification/formal_main_8_r05.json) · [含 CPU、CUDA、FFT、LU、GMRES 的成本表](results/from_xinan_main_8l_128_r05/analysis/TABLES_A_ZH.md)

|方法|全图 L2|内部 L2|背景 L2|IoU|未见发射|成功 / 12|L2>1.5|墙钟 秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Soft-CIE|.904|.877|.138|.009|.447|0|0|90.06|
|VL-CIE|.898|.886|.161|.004|.435|0|0|87.82|
|FH-CIE|.968|.768|.068|.016|.699|1|0|104.55|
|FH-VL-CIE|.964|.768|.072|.015|.661|1|0|104.78|

两条跳频仅恢复 0003 非均匀体，其共同暖材料已有 L2 .03849、内部 L2 .03337、IoU .96618。FH-CIE 与 FH-VL-CIE 分别在 22.93、23.24 秒付完暖图的首笔高频原审计。最终 L2 .02635/.02623、IoU .98303/.98422、独立发射误差 .02943/.02970。每臂另外 11 件的暖图均未过材料门槛，高频阶段新增恢复为零。四臂 46 条终点失败的轨迹有 1,847 个合格入池候选，逐个用材料门槛离线核对，达标为零。 [0003 同色标 PNG](results/from_xinan_main_8l_128_r05/analysis/figures/A3_material_first_recovery_large_main_0003__8l_n128.png) · [PDF](results/from_xinan_main_8l_128_r05/analysis/figures/A3_material_first_recovery_large_main_0003__8l_n128.pdf) · [首次达标墙钟 PNG](results/from_xinan_main_8l_128_r05/analysis/figures/A3_recovery_over_paid_time.png) · [PDF](results/from_xinan_main_8l_128_r05/analysis/figures/A3_recovery_over_paid_time.pdf)

12 件逐件配对中，FH-VL-CIE 的独立发射误差较 FH-CIE 干净版改善 6 件、持平 2 件、变差 4 件，平均改善 .01585，按材料重采样的 95% 区间为 −.00054 至 .03894。两臂实际暖图逐像素相同 10 件，最大暖材料相对差 2.98%。同暖图的 0008 把独立发射误差从 .3654 降到 .3553，同时材料 L2 从 .6579 升到 .6630、IoU 从 .2520 降到 .2445。6λ 两网格曾恢复的 0005 在 8λ 暖启 L2 已达 1.732，两终点 IoU 均低于 .001。 [0008 同色标 PNG](results/from_xinan_main_8l_128_r05/analysis/figures/A3_material_largest_FHVL_loss_large_main_0008__8l_n128.png) · [PDF](results/from_xinan_main_8l_128_r05/analysis/figures/A3_material_largest_FHVL_loss_large_main_0008__8l_n128.pdf) · [逐件配对](results/from_xinan_main_8l_128_r05/analysis/RESULTS_SUMMARY.json)

两臂各 12 件的暖图与空气均已付原高频审计。每臂只有 0003 的暖图目标低于空气。另 11 件在 115 秒内均无材料恢复。8λ 合规主组重复了 6λ 的观察。10λ／160² 主组另含暖图目标低于空气而未恢复的实例。同网格的九点求解器 12/12 件原方程复算合格，成功率仍受暖材料和反演路径约束。 [暖图与空气原目标分组](results/from_xinan_main_8l_128_r05/analysis/RESULTS_SUMMARY.json) · [8λ 原求解器复核](verification/formal_a2_8_r05.json)

### 6λ 和 8λ 的共同墙钟与材料误差

三档网格共重放 144 条正式主组记录，对应同一批 12 件独立材料。每次原审计完成时，取截止当时原训练目标最低的合格候选，读取该候选封存后的材料评分。各档从四臂对全部 12 件都已有合格候选时起，使用固定分母比较实际墙钟和全图 L2 中位数。短时点取自原 60、95、115 秒调度轨迹。逐个从已付候选直接重选，重算的四项材料中位数与分析回执完全一致。 [原墙钟和四项原指标](results/verified_common_clock_6_8_r05/CLOCK_COMPARISONS.json) · [PNG](results/verified_common_clock_6_8_r05/A3_common_clock_material_l2.png) · [PDF](results/verified_common_clock_6_8_r05/A3_common_clock_material_l2.pdf)

|末频 / 网格|四臂齐备（秒）|最低中位 L2 的方法|首次最低（秒）|最低中位 L2|该方法终点中位 L2|
|---|---:|---|---:|---:|---:|
|6λ / 96²|18.36|VL-CIE|19.09|.91190|.94903|
|6λ / 128²|29.40|VL-CIE|29.40|.91562|.95625|
|8λ / 128²|35.13|Soft-CIE|38.38|.87389|.90381|

在这个共同时间窗内，全部八个墙钟–全图 L2 前沿点来自单频方法。两种单频臂在三个网格均为 0/12 材料达标，两条跳频臂分别在三档保住 2/12、2/12 和 1/12。以 6λ / 128² 的 95 秒终点为例，单频 VL-CIE 与 FH-VL-CIE 的全图 L2 中位数为 .956 和 .976，内部 L2 则为 .907 和 .560，IoU 为 .009 和 .283。内部误差和轮廓的中位数给出了与全图 L2 不同的方法排序。早期最低值来自封存后判读，在线选点仍只用原训练目标。 [共同时间窗与终点的完整回执](results/verified_common_clock_6_8_r05/CLOCK_COMPARISONS.json)

### 虚拟吸收阶段实际生成的候选

从 6λ 和 8λ 合规主组核对 FH-VL-CIE 与 FH-CIE 的 36 条配对视图、12 件独立材料。FH-VL-CIE 在虚拟吸收非零的阶段生成 204 幅按时通过原无损方程审计的候选，其中 63 幅一度使原训练目标最低，对应 11 条轨迹。50 幅候选同时满足三项材料门槛，它们全部来自入场暖材料已达标的轨迹。逐条重新计算抛光前的原目标最小值，27 幅抛光起点来自末段零吸收更新，9 幅是空气。该统计辨别候选产生的阶段，整个计算路径仍连续经过虚拟吸收阶段。 [原回执与逐候选索引](results/verified_hop_evidence_6_8_r05/MATCHED_HOP_EVIDENCE.json)

按各臂实际末端输出配对，加入虚拟吸收后，共同满接收环的未见发射误差在 21/36 条视图降低。其中 19 条的全图 L2、内部 L2 或 IoU 至少一项变差，只有 1 条在留出与这三项材料指标上同时改善。按逐像素相同的低频暖图再看，16 对中 8 对的未见发射改善，其中 6 对至少一项材料指标退化。唯一同时改善的是 8λ 的 0005。未见场从 .79782 降到 .79728，全图 L2 从 .9600 降到 .9524，内部 L2 从 .9589 降到 .9509，IoU 从 .00031 升到 .00062，仍远低于材料门槛 .70。配对以 \(10^{-12}\) 为数值持平容差。相同暖图子组是封存后的等起点观察，同机时钟和阶段更新次数保留原记录。 [逐件同暖判定及原数据差值](results/verified_hop_evidence_6_8_r05/MATCHED_HOP_EVIDENCE.json)

### 从实际起跳暖图到末图的独立发射对照

固定相同末频、材料网格和未见 16 发，给两条跳频臂各自的原暖图补算无损盲源复场。6λ 两格与 8λ 一格有 72 条材料–网格–方法配对，涉及同一批 12 个独立材料。16 对暖图逐像素相同，实算 56 幅，各 16 发全部通过原方程。最大逐源相对残差为 \(9.93\times10^{-9}\)，与四个以前保存的同材料同源结果相比，复场最大相对差 \(1.76\times10^{-14}\)。Mac 四个工作进程共花 84.67 秒墙钟、282.08 CPU 秒，计 56 次 LU、58,808 次二维 FFT 或逆 FFT 与 22,784 个 GMRES 源步。暖图复场全部封存后才读取独立观测和材料。 [逐源原回执](results/verified_hop_holdout_6_8_r05/SEALED_WARM_FIELDS.json) · [逐件评分](results/verified_hop_holdout_6_8_r05/SCORES.json)

72 条从暖图到末图的记录均降低了独立发射误差。其中 56 条的全图 L2、内部 L2 或 IoU 至少有一项退化，54 条内部 L2 上升，40 条 IoU 下降。14 条的独立发射误差与三项材料指标同时改善。10 次几何达标均在暖图时已经达到，末频新增达标为零。下表是各档 12 件材料的中位数。 [完整配对和计算费用](results/verified_hop_holdout_6_8_r05/WARM_TERMINAL_SUMMARY.json) · [PNG](results/verified_hop_holdout_6_8_r05/warm_terminal_holdout.png) · [PDF](results/verified_hop_holdout_6_8_r05/warm_terminal_holdout.pdf)

|末频 / 网格|方法|未见发射误差|内部 L2|IoU|暖图 → 末图达标|
|---|---|---:|---:|---:|---:|
|6λ / 96²|FH-CIE|1.187 → .746|.479 → .565|.286 → .289|2 → 2|
|6λ / 96²|FH-VL-CIE|1.173 → .666|.510 → .582|.264 → .291|2 → 2|
|6λ / 128²|FH-CIE|1.177 → .630|.479 → .582|.283 → .287|2 → 2|
|6λ / 128²|FH-VL-CIE|1.177 → .610|.481 → .560|.283 → .283|2 → 2|
|8λ / 128²|FH-CIE|1.190 → .699|.539 → .768|.238 → .016|1 → 1|
|8λ / 128²|FH-VL-CIE|1.190 → .661|.539 → .768|.238 → .015|1 → 1|

8λ 的 0003 起跳时已达标，FH-VL-CIE 将独立发射误差从 .131 降至 .030，IoU 从 .966 升至 .984。同频的 0005 经 FH-CIE 后，独立发射误差由 1.306 降至 .798，IoU 从 .283 降至 .00031，内部 L2 从 .543 升至 .959。在 6λ / 96² 的 0009 上，FH-CIE 将独立发射误差从 1.225 降到 .818，同时 IoU 从 .337 降至 0。场预测在这些视图上普遍改善，几何走势随对象和起跳材料而异。 [0003 同色标图](results/sealed_cross_scale_warm/paired_material_0003.png) · [0005 同色标图](results/sealed_cross_scale_warm/paired_material_0005.png) · [逐件原分](results/verified_hop_holdout_6_8_r05/SCORES.json)

### 8λ 同一材料的 256² 无损盲源复算

在已封存的 8λ 主组固定 12 件材料的实际暖图和末图，每个 128² 像素原值复制到四个 256² 子像素。原 16 个未见发射、72 个接收及 256² 观测在两格间共用。两臂和两阶段的 48 个材料位置中，有 36 幅不同材料。576 个右端全部通过原方程逐源检查，最大相对残差 \(9.75\times10^{-9}\)。用原复场独立重算无噪及带噪误差，与评分文件的最大差为零。传播差与细网数据差的平方分解使用带符号交叉项，最大闭合误差 \(1.11\times10^{-15}\)。三进程 Mac 前向耗 163.83 秒墙钟、441.80 CPU 秒，包含 36 次 LU、25,598 次二维 FFT 或逆 FFT 和 9,764 个 GMRES 源步。 [封存复场和逐源回执](results/verified_hop_holdout_8_fine_r05/SEALED_REFINED_FIELDS.json) · [原分数与误差分解](results/verified_hop_holdout_8_fine_r05/REFINED_SCORES.json)

|传播网格|FH-CIE 独立场中位数，暖图 → 末图|FH-VL-CIE 独立场中位数，暖图 → 末图|末图逐件较低，FH-CIE / FH-VL-CIE / 持平|
|---|---:|---:|---:|
|128²|1.190 → .699|1.190 → .661|4 / 6 / 2|
|256²|1.200 → .688|1.200 → .755|6 / 4 / 2|

细化传播后，两臂仍各有 12/12 件降低了从暖图到末图的未见发射误差。两臂终点的相对排序随传播网格而变，12 件中 4 件互换谁的误差更小。已达标的 0003 的 FH-VL-CIE 暖图至末图在 128² 为 .131 → .030，在 256² 为 .171 → .147。反例 0005 的 FH-CIE 末图在 256² 仍把未见发射误差从 1.351 降到 .799，该末图的封存材料 IoU 为 .00031。这组固定材料的复算同时支持末频改善场预测及方法差异对传播离散的敏感性。 [逐件配对原分](results/verified_hop_holdout_8_fine_r05/REFINED_SCORES.json) · [PNG](results/verified_hop_holdout_8_fine_r05/nested_warm_terminal.png) · [PDF](results/verified_hop_holdout_8_fine_r05/nested_warm_terminal.pdf)

### 同一 128² 材料的 6λ 到 8λ 失效

同一 12 件材料的两组封存结果逐件配对。两条跳频臂都保住了 0003，只丢失 0005，暖图与末频的得失集合一致。0005 的低频材料在 2λ 路线达到 L2 .322、内部 .240、IoU .795，在 2.5λ 路线已变为 1.732、.543、.283。8λ 的错误外环在暖图已出现，两个末频终点都退到近空气的低对比解。6λ、8λ 使用不同末频阵列与实际预算，此处先定位失败出现的阶段。 [12 件配对](results/sealed_cross_scale_warm/PAIRED_GEOMETRY.json) · [0005 同色标 PNG](results/sealed_cross_scale_warm/paired_material_0005.png) · [PDF](results/sealed_cross_scale_warm/paired_material_0005.pdf) · [0003 同色标 PNG](results/sealed_cross_scale_warm/paired_material_0003.png) · [PDF](results/sealed_cross_scale_warm/paired_material_0003.pdf)

将 0003、0005 的两幅原暖图交叉送入两份末频原正演，八个结果均通过逐源原方程，最坏残差 \(6.96\times10^{-9}\)，含写入实付 65.93 秒。每个末频内部共用训练阵列、掩码、带噪场和独立 16 发方向。0003 的两幅暖图在两个末频的原目标都小于 .018，独立发射误差为 .102–.163。0005 的合格 2λ 暖图在同一 8λ 原场下，训练目标 .33198，优于该频坏暖图的 .81440 与空气的 .5。两种原 8λ 跳频选出的近空气终点目标还低，为 .31656/.31309。该合格暖图的独立发射误差 .85486，也高于两坏终点的 .79782/.79728。 [固定交叉原正演合同](results/sealed_cross_scale_warm/PROTOCOL_ZH.md) · [复场、清场和留出核验](results/sealed_cross_scale_warm/CROSS_SCALE_SCORE.json)

对 0005 的合格暖图，8λ 原训练端口相对于实测的归一平方误差为 .664，其中幅度项 .223、相位项 .441。仅缩放同一预测复场的最优正倍率为 .649，诊断残差仍为 .725。用细网清场替换带噪分子，保持同一归一，合格暖图与空气的目标差从 −.16802 变为 −.16633。这个物体同时暴露了低频生成端失效和末频候选排序冲突。 [逐项端口分解](results/sealed_cross_scale_warm/CROSS_SCALE_SCORE.json)

把三份 128² 材料逐单元原值分配到 256² 传播网格，同时保持原观测和共同材料正则项。合格暖图的 8λ 目标从 .33198 增到 .34680，仍排在两幅原低对比终点 .31714/.31426 后面。256² 的原独立 16 发误差仍是 .87570 对 .79873/.79905。同三幅材料在 2λ 原场上的目标为 .00661、.54189、.55079，独立发射误差为 .07378、1.04149、1.05013。六次额外原正演实付 87.09 秒，最坏逐源残差 \(9.77\times10^{-9}\)。 [固定候选与传播格合同](results/sealed_cross_scale_warm/ENDPOINT_RANK_PROTOCOL_ZH.md) · [逐源原回执及目标比较](results/sealed_cross_scale_warm/endpoint_rank/RANK_COMPARISONS.json)

对 0005 的这三个固定候选，给原 2λ 目标超过 3.35% 的权重，即可在 128² 的双频目标下将合格暖图排在两个旧终点前。8λ 使用 256² 原传播时，交叉权重上升到 5.64%。换回清场而保持带噪分母时，三个 256² 高频候选的目标排序相同。在这件已暴露材料上，保留低频观测改变了候选排序，单独细化高频传播保持了原排序。结果只涉及固定候选的比较。 [排序 PNG](results/sealed_cross_scale_warm/endpoint_rank/original_objective_rank.png) · [PDF](results/sealed_cross_scale_warm/endpoint_rank/original_objective_rank.pdf)

#### 共享正确暖图后的 8λ 实际反演

四臂固定同一 2λ 暖图、同一 8λ 原观测和 115 秒末频限额。两种 CIE 分别配带或不带原 2λ 可行性条件。公开 2λ 噪声线 .08929，暖图原 2λ 训练误差 .11496，保留臂以二者较大值为门槛。四臂全由 Mac 原方程完成后封存评分。共享暖图在 128² 的 L2 .32229、内部 .23985、IoU .79520，8λ 独立发射误差 .85486。下表训练目标含共同正则，独立发射误差均用各自频带的原 16 发清场。 [已暴露对象的四臂合同](results/sealed_cross_scale_warm/retained_low/PROTOCOL_ZH.md) · [完整结果与配对](results/sealed_cross_scale_warm/retained_low/SCORES.json)

|末频方法|2λ 条件|全图 L2|内部 L2|IoU|8λ 原目标|8λ 独立发射|2λ 独立发射|末频秒|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|FH-CIE|丢弃|.31136|.22677|.81159|.13337|.56755|.12200|88.44|
|FH-VL-CIE|丢弃|.31055|.22600|.81278|.13640|.57344|.12272|88.86|
|FH-CIE|保留|.32229|.23985|.79520|.33198|.85486|.07378|108.22|
|FH-VL-CIE|保留|.32229|.23985|.79520|.33198|.85486|.07378|108.76|

从正确暖图出发，直接推进两臂最终的几何与盲场都改善。两条保留臂各有 9 个合格的原 8λ 已付候选，其中 8 个过材料门，只有暖图过原 2λ 门。低频检查各自占约 22.14、22.25 秒。对同一丢弃池事后加门也只会选回暖图。对同一保留池撤门时，两种方法都会选择另一幅过材料门的图，8λ 独立发射误差为 .67403。原 2λ 训练误差在两幅直接终点为 .15059、.15115；严格门槛在本件挡住了可复核的高频改善，在线低频检查还改变了候选形成的时间。在已暴露 0005 上，正确低频起点的收益可证，虚拟吸收和保留硬门的额外恢复优势均未出现。两件独立开发材料采用事先固定的同一实测合同复验。 [同色标 PNG](results/sealed_cross_scale_warm/retained_low/fixed_hop_materials.png) · [PDF](results/sealed_cross_scale_warm/retained_low/fixed_hop_materials.pdf) · [逐候选误差平面 PNG](results/sealed_cross_scale_warm/retained_low/original_candidate_pools.png) · [PDF](results/sealed_cross_scale_warm/retained_low/original_candidate_pools.pdf) · [独立开发预登记](results/development_retained_two_lambda/PROTOCOL_ZH.md)

#### 两件独立 8λ 材料的低频保留复验

独立开发 0005（Austria 类）与 0006（腔体）由 256² 原方程生成各自的带噪双频资料。两件均用 2λ 的 48 发×64 收和 8λ 的 64 发×72 收，每频另有 16 发。四批细网原核的最大逐源残差不超过 \(9.74\times10^{-9}\)。每件只生成一张 2λ 暖图，各跑四条 8λ 路线，全部在线结果封存后才读取材料和留出复场。八条路线及 37 个原 8λ 已审计候选均未达到材料门槛。 [原采集](results/development_retained_two_lambda/ACQUIRED.json) · [封存记录](results/development_retained_two_lambda/SEALED_ONLINE.json) · [逐臂原分数与计算费用](results/development_retained_two_lambda/REPLICATION.json)

|材料|2λ 约束|全图 L2|内部 L2|背景 L2|IoU|2λ 未见发射|8λ 未见发射|末频墙钟，秒|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|0005|取消|.981|.981|.025|0|1.002|.933|78.43 / 87.36|
|0005|保留|1.397|.543|1.287|.299|.259|1.178|88.68 / 88.59|
|0006|取消|.987|.987|.016|0|.985|.945|92.88 / 86.38|
|0006|保留|.713|.444|.558|.483|.253|1.331|108.37 / 103.88|

对同一件、同一约束策略，两条末频方法实际选出的材料逐像素相同。墙钟依次列 FH-CIE 和 FH-VL-CIE，另计共用 2λ 暖图的 24.79 秒和 25.46 秒。两件的保留臂逐像素返回各自暖图，付出约 8.63–17.19 秒低频原审计。取消约束后的四条路线虽降低末频预测误差，但都走到近似空气，目标内部误差约为 1，IoU 均归零。对同一取消池事后加门，四条均回到暖图。对同一保留池撤门，四条均选空气。原方程选点复算差不超过 \(3.22\times10^{-15}\)。固定约束能阻止退回空气，却无法把这两件错误暖图推入正确盆地。已暴露 0005 的正例依赖原来就正确的暖图。 [Austria 类同色标 PNG](results/development_retained_two_lambda/cases/large_development_0005__8l/fixed_hop_materials.png) · [PDF](results/development_retained_two_lambda/cases/large_development_0005__8l/fixed_hop_materials.pdf) · [腔体同色标 PNG](results/development_retained_two_lambda/cases/large_development_0006__8l/fixed_hop_materials.png) · [PDF](results/development_retained_two_lambda/cases/large_development_0006__8l/fixed_hop_materials.pdf)

## A3　10λ、160² 正式合规主组

12 件独立材料用 384² 原数据、末频 72 发×96 收、每方法 170 秒共同预算。48 次反演的各 16 个独立发射均通过原方程资格。复核了 1,604 个已付候选的原训练误差和原目标，最大绝对差为 \(5.33\times10^{-15}\) 和 \(6.88\times10^{-15}\)。未恢复的方法运行中，已付候选均未达到三项材料门槛。 [独立复算](verification/formal_main_10l_160_r05.json) · [逐对象得分](results/from_xinan_main_10l_160_r05/scores/main.csv)

|方法|材料恢复|全图 L2|内部 L2|背景 L2|IoU|独立发射误差|墙钟秒|
|---|---:|---:|---:|---:|---:|---:|---:|
|Soft-CIE|0/12|.907|.899|.116|.007|.458|146.01|
|VL-CIE|0/12|.911|.898|.111|.005|.458|134.40|
|FH-CIE|1/12|.973|.972|.040|0|.778|153.67|
|FH-VL-CIE|1/12|.972|.971|.039|0|.766|153.37|

表中误差与墙钟均为中位数。四臂在 51.26 秒均已有可选材料，之后的共同时钟曲线沿原目标选点。单频臂的独立复场误差中位数更低，材料恢复仍为零。给稀疏跳频加入虚拟吸收后，12 件的独立发射误差在 5 件下降、4 件持平、3 件上升，平均下降 .00248，按材料重采样的 95% 区间为 −.00243 至 .00861。两条路线的材料达标逐件一致。 [含 CPU、CUDA、FFT、LU 和 GMRES 的完整表](results/from_xinan_main_10l_160_r05/analysis/TABLES_A_ZH.md) · [共同墙钟 PNG](results/from_xinan_main_10l_160_r05/analysis/figures/A3_common_clock_material_l2.png) · [PDF](results/from_xinan_main_10l_160_r05/analysis/figures/A3_common_clock_material_l2.pdf)

两条跳频的唯一成功件是非均匀体 0003。共同 3λ 暖图的全图 L2、内部 L2、IoU 已达 .030、.026、.980。末图全图 L2 均约 .025，IoU 分别为 .969 与 .971。每臂有 2 件暖图的 10λ 原训练目标低于空气，1 件达标。另 10 件均未恢复。第二件低于空气的多环 0000 在两臂末图全图 L2 为 .362/.361、内部 L2 为 .279/.279，IoU 仅 .536/.538。首次 10λ 主组体现了低频正确暖图的延续，也给出了公开原目标低于空气但仍未进入正确材料盆地的反例。 [0003 同色标 PNG](results/from_xinan_main_10l_160_r05/analysis/figures/A3_material_first_recovery_large_main_0003__10l_n160.png) · [PDF](results/from_xinan_main_10l_160_r05/analysis/figures/A3_material_first_recovery_large_main_0003__10l_n160.pdf) · [0000 同色标 PNG](results/from_xinan_main_10l_160_r05/analysis/figures/A3_material_first_audited_view_large_main_0000__10l_n160.png) · [PDF](results/from_xinan_main_10l_160_r05/analysis/figures/A3_material_first_audited_view_large_main_0000__10l_n160.pdf)

两臂有 11/12 件暖图逐像素相同。FH-VL-CIE 共记录 34 个已付的正光学厚度候选，8 个达材料门槛，均来自已达标的暖图。12 条路线抛光前和末图选点均未选中正厚度候选。 [暖图分组、逐候选及成对统计](results/from_xinan_main_10l_160_r05/analysis/RESULTS_SUMMARY.json)

另对 13 幅不同暖图重算原末频的 16 个独立发射，208 个右端均通过，最大原残差 \(9.78\times10^{-9}\)。从暖图到末图，24 条跳频路径的未见发射误差全部下降，各臂都从中位数 1.270 降至约 .77。22 条至少一项材料指标退化。两臂的内部 L2 中位数从 .639/.635 升至 .972/.971，IoU 从 .170/.171 降至 0。与三个较小网格合看，四格共 96 条路径的独立场误差均下降，78 条至少一项材料指标退化，新增达标为零。10λ 暖图重算另计 Mac 墙钟 65.36 秒、CPU 118.35 秒、19,989 次二维 FFT 或逆 FFT、13 次 LU 和 7,824 个 GMRES 源步。 [逐源暖图回执](results/verified_hop_holdout_10_160_r05/SEALED_WARM_FIELDS.json) · [暖图与末图复场误差汇总](results/verified_hop_holdout_10_160_r05/WARM_TERMINAL_SUMMARY.json) · [PNG](results/verified_hop_holdout_10_160_r05/warm_terminal_holdout.png) · [PDF](results/verified_hop_holdout_10_160_r05/warm_terminal_holdout.pdf)

## A3　10λ、192² 正式合规主组

12 件独立材料用同一 384² 原观测、72 发×96 收、每方法 220 秒共同预算。48 个终点各 16 个独立发射通过原方程要求。独立重算 1,462 个已付候选的原目标，最大绝对差 \(4.66\times10^{-15}\)。46 条失败轨迹的 1,406 个已付候选无一通过材料门。 [独立复算](verification/formal_main_10l_192_r05.json) · [逐对象得分](results/from_xinan_main_10l_192_r05/scores/main.csv)

|方法|材料恢复|全图 L2|内部 L2|背景 L2|IoU|独立发射误差|墙钟秒|
|---|---:|---:|---:|---:|---:|---:|---:|
|Soft-CIE|0/12|.909|.904|.117|.007|.471|199.84|
|VL-CIE|0/12|.908|.901|.111|.004|.456|200.94|
|FH-CIE|1/12|.971|.970|.038|0|.785|199.19|
|FH-VL-CIE|1/12|.973|.972|.036|0|.785|201.39|

四臂在 66.87 秒均有按时审计候选。两条跳频的材料成功集合仍只有 0003。其共同 3λ 暖图的全图 L2 .0302 和 IoU .9809，末图分别为 .01994/.01998 和 .9767/.9767。两臂均有 0000、0003 两件的暖图原目标低于空气，0000 的末图 IoU 分别为 .527、.529。加虚拟吸收后，12 件的独立发射误差有 6 件下降、3 件持平、3 件上升，逐件平均下降 .00260，95% 区间 −.00092 至 .00762。 [完整费用表](results/from_xinan_main_10l_192_r05/analysis/TABLES_A_ZH.md) · [0003 同色标 PNG](results/from_xinan_main_10l_192_r05/analysis/figures/A3_material_first_recovery_large_main_0003__10l_n192.png) · [PDF](results/from_xinan_main_10l_192_r05/analysis/figures/A3_material_first_recovery_large_main_0003__10l_n192.pdf)

12 对中 9 对的跳频暖图逐像素相同。FH-VL-CIE 的 29 个已付正光学厚度候选有 6 个达到材料门，均来自 0003 已达标暖图。抛光前和末图的原选点均未选中正厚度候选。 [同暖图对照、候选账本和配对区间](results/from_xinan_main_10l_192_r05/analysis/RESULTS_SUMMARY.json) · [共同墙钟 PNG](results/from_xinan_main_10l_192_r05/analysis/figures/A3_common_clock_material_l2.png) · [PDF](results/from_xinan_main_10l_192_r05/analysis/figures/A3_common_clock_material_l2.pdf)

在 192² 上重新预测 15 幅不同暖图的末频未见发射。240 个右端全部通过，最大原相对残差 \(9.82\times10^{-9}\)。两臂各 12 条的末频独立发射误差均下降，中位数皆由 1.277 降至 .785，24 条中有 22 条至少一项材料指标退化。五个主网格合计 120 条跳频路径均改善末频独立发射误差，100 条发生至少一项材料退化，新增材料达标为零。192² 暖图末频复算实付 Mac 墙钟 81.03 秒、CPU 148.32 秒、17,375 次二维 FFT 或逆 FFT、15 次 LU 和 6,752 个 GMRES 源步。 [原逐源回执](results/verified_hop_holdout_10_192_r05/SEALED_WARM_FIELDS.json) · [暖图到末图配对](results/verified_hop_holdout_10_192_r05/WARM_TERMINAL_SUMMARY.json) · [PNG](results/verified_hop_holdout_10_192_r05/warm_terminal_holdout.png) · [PDF](results/verified_hop_holdout_10_192_r05/warm_terminal_holdout.pdf)

### 同一材料在 384² 原采集网格的复算

将每个 192² 像素原样复制到对应四个子像素，回平均逐元素一致。同样的两臂暖图与末图共 48 个状态，36 幅不同材料，均重算原测量的 16 个独立发射和 96 收。576 个原右端全部通过，最大原相对残差 \(9.99\times10^{-9}\)。独立范数重算与存档相对误差的最大差 \(2.22\times10^{-16}\)，粗细网平方误差分解最大闭合差 \(1.11\times10^{-15}\)。 [384² 原复场回执](results/verified_hop_holdout_10_fine_r05/SEALED_REFINED_FIELDS.json) · [逐件误差与配对排名](results/verified_hop_holdout_10_fine_r05/REFINED_SCORES.json)

两臂在细网复算均为 12/12 的末图盲源误差低于各自暖图，两臂中位数均约 \(1.273\to .786\)。两臂末图逐件比较，192² 和 384² 都是 FH-CIE 胜 3 件、FH-VL-CIE 胜 6 件、持平 3 件，12 对次序完全一致。8λ 的对应复算有四对次序变化。相同材料的末频误差改善在两次细网复算中均保留，方法排名对网格的敏感性在两批不同。384² 复算实付 Mac 墙钟 550.16 秒、CPU 1,032.76 秒、25,108 次二维 FFT 或逆 FFT、36 次 LU 和 9,568 个 GMRES 源步。 [192² 与 384² 配对 PNG](results/verified_hop_holdout_10_fine_r05/nested_warm_terminal.png) · [PDF](results/verified_hop_holdout_10_fine_r05/nested_warm_terminal.pdf)

## A3　末频改善与起始频带的预测损失

将五个已封存主网格的同一分片材料放回原起始频带，重算每幅图在原 16 个独立发射下的复场。评分使用 256² 或 384² 存档的细网清场，沿用原接收角。原反演只按原合同的训练目标选点。120 条路径中，起始频带误差在 116 条升高。双频同时改善的四条均来自 0003 在 6λ／128² 与 10λ／192² 的两臂，各暖图已达到材料门槛。五格配对的是同一组 12 件独立材料。 [6λ、8λ 逐件评分](results/verified_hop_low_6_8_r05/LOW_HOLDOUT_SCORES.json) · [10λ／160²](results/verified_hop_low_10_160_r05/LOW_HOLDOUT_SCORES.json) · [10λ／192²](results/verified_hop_low_10_192_r05/LOW_HOLDOUT_SCORES.json)

|频带跃迁／网格|FH-CIE 起始频带误差中位数|FH-VL-CIE 起始频带误差中位数|末频降且起始频带升|
|---|---:|---:|---:|
|2λ→6λ／96²|.300→.521|.301→.533|24/24|
|2λ→6λ／128²|.253→.517|.240→.506|22/24|
|2.5λ→8λ／128²|.287→.812|.287→.648|24/24|
|3λ→10λ／160²|.330→.997|.347→.997|24/24|
|3λ→10λ／192²|.340→.998|.321→.998|22/24|

写 \(a=\|\hat y\|/\|y\|\)，\(c=\operatorname{Re}\langle y,\hat y\rangle/(\|y\|\|\hat y\|)\)，则平方相对误差为 \(1+a^2-2ac\)，逐图最大闭合差 \(1.33\times10^{-15}\)。6λ、8λ 的两臂末图幅值比中位仍在 .977–1.009，归一化实内积下降。10λ 的两臂幅值比由 .999/.999 降至 .359/.387，归一化实内积由 .947/.941 降至 .173/.189。成功件 0003 的 3λ 误差也由 .0417 升至 .0585，同时保持材料达标。 [6λ、8λ PNG](results/verified_hop_low_6_8_r05/two_band_holdout.png) · [PDF](results/verified_hop_low_6_8_r05/two_band_holdout.pdf) · [10λ PNG](results/verified_hop_low_10_160_r05/two_band_holdout.png) · [PDF](results/verified_hop_low_10_160_r05/two_band_holdout.pdf)

6λ 与 8λ 重算的 125 幅不同材料共 2,000 个原右端，最大残差 \(9.82\times10^{-9}\)，实付 Mac 墙钟 100.08 秒、CPU 192.04 秒、79,645 次二维 FFT 或逆 FFT、125 次 LU 和 30,208 个 GMRES 源步。10λ／160² 重算 34 幅、544 个原右端，最大残差 \(9.85\times10^{-9}\)，实付 52.77 秒、CPU 93.65 秒、19,032 次二维 FFT 或逆 FFT、34 次 LU 和 7,164 个 GMRES 源步。10λ／192² 重算 36 幅、576 个原右端，最大残差 \(8.75\times10^{-9}\)，实付 81.33 秒、CPU 147.84 秒、20,228 次二维 FFT 或逆 FFT、36 次 LU 和 7,616 个 GMRES 源步。所有新右端通过 \(10^{-8}\) 原方程资格。 [6λ、8λ 逐源回执](results/verified_hop_low_6_8_r05/SEALED_LOW_FIELDS.json) · [10λ／160² 逐源回执](results/verified_hop_low_10_160_r05/SEALED_LOW_FIELDS.json) · [10λ／192² 逐源回执](results/verified_hop_low_10_192_r05/SEALED_LOW_FIELDS.json) · [10λ／192² PNG](results/verified_hop_low_10_192_r05/two_band_holdout.png) · [PDF](results/verified_hop_low_10_192_r05/two_band_holdout.pdf)

取 \(b=ac\)，写 \(\hat y=by+u\) 且 \(\operatorname{Re}\langle y,u\rangle=0\)。起始频带的平方相对误差分为 \((1-b)^2\) 与 \(\|u\|^2/\|y\|^2\)。10λ 两网格各 24 条路径的第一项均增加。160² 两项配对增量中位数为 .87135 与 .00870，192² 为 .87144 与 .01293。6λ／96²、6λ／128² 与 8λ／128² 各有 6、2、2 条路径在第一项未增时仍出现完整复场误差上升，损失来自正交项。由此以低频训练观测定义同类投影，选两件独立开发材料检验约束该投影是否能生成更好的高频候选。 [复场分解和逐件评分](results/verified_hop_low_6_8_r05/LOW_HOLDOUT_SCORES.json) · [10λ／160² 分解](results/verified_hop_low_10_160_r05/LOW_HOLDOUT_SCORES.json) · [10λ／192² 分解](results/verified_hop_low_10_192_r05/LOW_HOLDOUT_SCORES.json) · [开发合同与伴随推导](results/development_low_field_projection/PROTOCOL_ZH.md)

### 用起始频带投影约束候选方向

Astra 在实盒内限制低频训练复场投影 \(b\) 的一阶变化，使预测的 \(|b-1|\) 不增。法向 \(q=\nabla b\) 只用原低频伴随，盒内单乘子二次规划产生一个新方向。对照的同一个高频梯度与同一对角度量、匹配后的全步和半步均经两频原正演。末端选择仍由原高频训练目标决定，保留共同已付高频参考。 [冻结合同及推导](results/development_low_field_projection/PROTOCOL_ZH.md) · [复现实验](probe_low_field_projection.py)

8λ Austria 类 0005 的投影约束未触发，两方向重合。全步线性预测 \(b\) 由 .945 升至 .993，原正演所得却为 .886。半步实测 .959，低频盲误差由 .259 降至 .258，高频盲误差由 1.178 降至 1.095。两步最低高频原目标 .557，高于空气 .500 及共同已付参考 .439，原选点返回同一参考图。这个例子给出了全步线性预测失效、半步复场恢复部分一致性的边界。 [8λ 原候选](results/development_low_field_projection/8l_0005/SEALED_ONLINE.json) · [独立两频评分](results/development_low_field_projection/8l_0005/SCORES.json) · [同色标 PNG](results/development_low_field_projection/8l_0005/fixed_hop_materials.png) · [PDF](results/development_low_field_projection/8l_0005/fixed_hop_materials.pdf)

10λ 双腔 0002 的两方向转开 8.51°。自由全步与投影全步的低频实测 \(b\) 为 .915 和 .940，原暖图为 .955。低频盲误差分别 .462、.431，暖图为 .357。投影全步的高频原目标 .692 略低于自由全步 .699，两者仍高于空气 .500 和共用参考 .411。其全图 L2、内部 L2、IoU 为 .950、.586、.235。两件开发材料的两臂均返回共用已付参考，新增恢复 0/2。该约束在双腔的同长度一步减少了频带冲突，投影的实际非线性变动和材料恢复仍未过门。 [10λ 原候选](results/development_low_field_projection/10l_0002/SEALED_ONLINE.json) · [独立两频评分](results/development_low_field_projection/10l_0002/SCORES.json) · [同色标 PNG](results/development_low_field_projection/10l_0002/fixed_hop_materials.png) · [PDF](results/development_low_field_projection/10l_0002/fixed_hop_materials.pdf)

8λ、10λ 两件方向试验各实付 Mac 墙钟 139.77、259.60 秒，CPU 137.40、255.51 秒。额外低频伴随各 8.62、17.14 秒。原候选评估分别计 59,640、73,008 次二维 FFT 或逆 FFT，6、10 次 LU，23,136、27,816 个 GMRES 源步。独立两频评分另计墙钟 28.51、54.87 秒。

在两件开发材料的存档带噪训练复场上，另复算盒内双侧位移的四阶中心差分。原伴随与差分的绝对差分别为 \(7.17\times10^{-10}\) 和 \(4.67\times10^{-11}\)。已付方向的存档梯度与差分的绝对差分别为 \(6.92\times10^{-10}\) 和 \(5.09\times10^{-10}\)。五次低频原前向与一次伴随的额外墙钟为 37.81、91.09 秒，最大原前向残差分别为 \(4.63\times10^{-12}\)、\(8.83\times10^{-13}\)。 [8λ 严格差分和逐源账本](results/development_low_field_projection/8l_0005/OBSERVED_DERIVATIVE.json) · [10λ 严格差分和逐源账本](results/development_low_field_projection/10l_0002/OBSERVED_DERIVATIVE.json)

## A3　高对比压力

### 6λ、128²

同一 4 件独立压力形状在峰值 \(\chi_{\max}=8,10,12,16\) 各用 256² 带噪原数据、48 发×64 收和 95 秒共同反演限额。两条跳频臂各 16 条轨迹均未通过三项材料门，每个峰值均各为 0/4。32 个末图各 16 个未见发射均通过原方程。独立复算的 1,021 个已付候选中无材料达标，原目标最大绝对差 \(3.22\times10^{-15}\)。失效从最低已测峰值 8 即出现，四档均未观察到跨相邻峰值的恢复。 [原独立复算](verification/formal_contrast_6l_r05.json) · [原逐件评分](results/from_xinan_contrast_6l_128_r05/scores/contrast.csv)

多环 0000 在峰值 8 的 FH-VL-CIE 给出本批最低全图 L2 .757，内部 L2 .546、IoU .311，离材料门仍有差距。其峰值 16 的独立发射误差为 .392，FH-CIE 为 .449，两幅图 IoU 都为零。两臂的四件留出误差中位数随峰值先升后降。每个峰值的原材料指标、逐方法墙钟及 GMRES 源步在完整表中保留。 [四个压力形状的图与表](results/from_xinan_contrast_6l_128_r05/analysis/TABLES_A_ZH.md) · [多环同色标 PNG](results/from_xinan_contrast_6l_128_r05/analysis/figures/A3_contrast_material_large_contrast_0000_6l_n128.png) · [PDF](results/from_xinan_contrast_6l_128_r05/analysis/figures/A3_contrast_material_large_contrast_0000_6l_n128.pdf)

### 8λ、128²

相同四类形状、四档峰值，使用 256² 带噪原场、64 发×72 收和 115 秒共同反演限额。两臂各 16 条，所有峰值均为 0/4。32 个末图的原独立发射求解全部合格。731 个已付候选均无材料达标，原目标独立重算最大绝对差 \(5.33\times10^{-15}\)。峰值 8 时，FH-VL-CIE 的全图 L2 中位数 .938，FH-CIE 为 .976，两者仍无达标件。 [原独立复算](verification/formal_contrast_8l_r05.json) · [原逐件评分](results/from_xinan_contrast_8l_128_r05/scores/contrast.csv)

多环 0000 在峰值 10 给出本组最低全图 L2 .755，内部 L2 .631、IoU .105，方法为 FH-VL-CIE。全组最低未见发射误差是峰值 16 的 Austria 类 0001，其 FH-CIE 得 .365，原材料全图 L2 .966、内部 L2 .962、IoU 0。 [完整压力表](results/from_xinan_contrast_8l_128_r05/analysis/TABLES_A_ZH.md) · [Austria 类同色标 PNG](results/from_xinan_contrast_8l_128_r05/analysis/figures/A3_contrast_material_large_contrast_0001_8l_n128.png) · [PDF](results/from_xinan_contrast_8l_128_r05/analysis/figures/A3_contrast_material_large_contrast_0001_8l_n128.pdf)

### 10λ、192²

四件压力形状沿用 384²、72 发×96 收原观测，两臂各限 220 秒。各峰值两臂均为 0/4，32 幅末图均通过未见发射的原方程核验，IoU 全为零。631 个已付候选无联合材料达标。峰值 8 的非均匀体 0003 在本批全图 L2 最低，FH-VL-CIE 得 .673，内部 L2 .673、IoU 0，未见发射误差 .576。 [逐件压力评分](results/score/contrast.csv) · [非均匀体同色标 PNG](results/final/figures/A3_contrast_material_large_contrast_0003_10l_n192.png) · [PDF](results/final/figures/A3_contrast_material_large_contrast_0003_10l_n192.pdf)

三档末频的 2,383 个高对比已付候选全部未达标，32 条每档和合计 96 条末图均有合格的原 Maxwell 留出预测。在每个末频、两个方法上，四件压力材料从最低测试峰值 8 到最高 16 的四个离散点均未恢复。完整表保留每件的相邻峰值状态、原目标、墙钟及源步。 [完整压力表与 12 幅同色标多峰值图](results/final/TABLES_A_ZH.md) · [全量核验](verification/formal_all.json)

## A3　稀疏跃迁的开发证据

算法保留高频无损暖电流 \(J_*\)，仅将 \(J-J_*\) 的传播换成 \(G(k_h+i\alpha)\)。独立 8λ 双椭圆、64 发72 收的算子见证中，直接给总场加耗造成 23.71% 端口偏差，先投影再加锚造成 26.62%，完整锚的偏差为 \(3.32\times10^{-15}\)。该性质只约束起跳附近的状态误差。两频整周歧义及大步材料扰动仍有反例。 [Astra 数值构造](ASTRA_A_THEORY_ZH.md)

首个 256²→96²、2→6λ 开发多环的高频仿射暖状态缺陷约 \(3.1\times10^{-7}\)，但两个暖材料的高频训练误差为 1.072 和 1.083。两条旧开发轨迹均返回同一弱对比解，全图 L2=.946、IoU=0、未见源 .943。单独扫描暖材料的幅值，最佳高频归一误差约为 1.000，而真实粗网格材料自身误差为 .288。开发结果仍需区分有限预算、跨网格失配与非线性假盆。 [初期配对](results/development_mac_r03/score/development.csv) · [幅值与真粗网诊断](results/development_mac_r03/amplitude_profile.json)

独立的低频复核实验在每次高频候选审计后重新检查已测低频，再按原高频目标选点。实跑的标准跳频与加耗跳频的 L2 分别为 .667、.655，IoU .048、.067，未见源 .946、1.085。两条都保住了部分暖材料，但该对象的结构阈值仍未达标。主比较仍保留原标准跳频和增量加耗两臂。 [低频复核评分](results/development_low_guard/score/development.csv)

确认版修复了独立复核发现的盘外电流泄漏。电流系数梯度采用 \(PM\)，物理方向用 \(M\) 映回盘域。末段扩大到盒内介质波数，并按粗网间距归一正则。公开双精度方向差分误差为 \(1.26\times10^{-13}\)，伴随误差 \(2.85\times10^{-17}\)，盘外电流为零。 [冻结条件](FROZEN_A_ZH.md) · [差分核验](verification/disk_current_fp64.json)

在同一独立开发多环的 52 秒 Mac 合同上，修订后的四法已重放并独立评分。跳频在这一对象上保留了较多材料，单频法对未见源的复场误差更低，四臂的 IoU 都远未达 .70。开发运行用于鉴别机制，正式 XINAN 计时与跨尺度结论另外计量。 [修订后四臂原分](results/development_mac_r04/score/development.csv) · [同色标 PNG](results/development_mac_r04/analysis/figures/A3_material_first_audited_view_large_development_0000__6l_n96.png) · [同色标 PDF](results/development_mac_r04/analysis/figures/A3_material_first_audited_view_large_development_0000__6l_n96.pdf)

|方法|全图 L2|IoU|末频未见发射|
|---|---:|---:|---:|
|Soft-CIE|.846|.006|.409|
|VL-CIE|.823|.000|.423|
|FH-CIE|.667|.174|.821|
|FH-VL-CIE|.661|.162|.834|

随后固定相同的已付低频暖材料，两条路径各从同一份材料和高频物理审计启动，单独计末频 42 秒。暖材料的全图 L2 为 .621、IoU 为 .185。FH-CIE 与 FH-VL-CIE 的末频训练误差为 .954、.947，未见源误差为 .956、.948，L2 为 .661、.657，IoU 为 .161、.159。两个末端均通过原状态方程的逐源校验，均未达到材料门槛。加耗缩小了这一启动下的复场差，提升幅度有限，形状重叠未提高。 [固定初值配对分数](results/development_fixed_hop/paired_scores.json) · [重放入口](replay_fixed_hop.py)

另以同一暖材料做 110 秒双频原方程对照。两臂都计算并计费两频真实正伴随、一次方向线性化以及两频候选的原方程检验，仅改变步进目标是否保留低频项。正向–伴随方向内积最大差 \(1.35\times10^{-10}\)。各付完四次合格更新。保留低频把低频误差从高频单目标臂的 .238 压到 .193，全图 L2 从 .665 降到 .652，IoU 从 .210 到 .216，末频未见源由 .743 升至 .799。两臂的 L2 都高于共享起点的 .621。这一开发反例排除了“仅用高频一阶 CIE 抛光才会失败”作为充分解释，保留低频也未恢复正确材料。 [双频原方程对照](results/development_retained_low/paired_scores.json) · [重放入口](probe_retained_low.py)

### 同一暖初值的频间分支检查

在 2→6λ 的 33 个原无损频点对固定暖材料、两臂封存终点和像素平均真材料正演。每点共用 16 个独立发射和 64 个接收，对照 256² 的无噪细网原复场。所有逐源原方程残差小于 \(10^{-8}\)。从低频主值起，按相邻频点的复数相位差延拓。筛出每点预测和参照幅值均高于该频点参考最大振幅 10%、相邻相位改变量小于 \(\pi/2\)、并在 0.125λ 与 0.25λ 两种间隔得到同一分支的共同通道。共有 68/1,024 条通道，占末频参考能量 41.29%。分支偏移占比按这 68 条通道的末频参考能量加权。 [原正演与完整阈值敏感度](results/development_frequency_phase_coarse_control/FREQUENCY_PHASE.json) · [原始复场](results/development_frequency_phase_coarse_control/original_ports.npz) · [PNG](results/development_frequency_phase_coarse_control/frequency_phase.png) · [PDF](results/development_frequency_phase_coarse_control/frequency_phase.pdf)

|固定材料|2λ 未见源相对复场误差|6λ 未见源相对复场误差|扫频中出现分支偏移的通道|偏移通道能量占比|
|---|---:|---:|---:|---:|
|共享低频暖材料|.118|1.071|1|0.257%|
|FH-CIE 终点|.165|.956|1|0.257%|
|FH-VL-CIE 终点|.160|.948|1|0.257%|
|像素平均的 96² 真材料|.042|.285|0|0%|

两种跳频在共同端口上得到相同的分支偏移通道与起始频点 3.625λ。把幅值筛选改成 5% 或 20%，两臂的加权分支记录也相同。本算例中，高频留出复场的微小改善未伴随可追踪端口的分支偏移减少。粗网格真材料对照给出的末频误差为 .285，两个反演终点仍在 .95 左右。上述结论限定于这一开发对象的固定材料扫频和可追踪端口。在线四臂仍只用冻结的原观测频点。 [固定暖材料配对](results/development_fixed_hop/paired_scores.json) · [离线扫频实现](audit_frequency_phase.py)

这里的分支索引记录从首频主值出发越过主值切口的状态。比如从 \(\pi-.01\) 走到 \(\pi+.01\)，分支索引变一，实际转角只有 .02 弧度。新增回执同时给出连续净转角、转角跨度达到一整周的能量比例及同一通道相对暖图的切口转移。8λ 已归档的 10% 门槛数据重算后仍为 57 条、占末频参考能量 41.11%。实际连续净转角的功率加权绝对均值为暖图 .050 周、直接 .161 周、中频先行 .176 周、中频居中 .045 周。 [原始 8λ 复数端口](results/development_8lambda_real_warm_phase/original_ports.npz) · [相位诊断实现](audit_frequency_phase.py)

### 2.5→8λ 的独立开发反例

第二件开发材料使用 256² 正演、128² 反演与 64 发 72 收，每臂有 150 秒共同 Mac 墙钟上限。四臂都达到各自原方程选点条件，全图 L2 均高于 .92，IoU 均低于 .002。单频 VL-CIE 的未见源场差 .497 已低于该例真粗网材料的 .544，其目标内部 L2 仍达 .918。此例说明，跨网格时拟合独立发射与恢复材料需要分别核验。两条跳频在预定墙钟内选到的低频暖材料相对相差 51.2%，因此四臂时钟对比中的跳频差异同时包含低频暖材料和末频加耗的影响。 [独立评分 CSV](results/development_8lambda_mac/score/development.csv) · [同色标 PNG](results/development_8lambda_mac/analysis/figures/A3_material_first_audited_view_large_development_0001__8l_n128.png) · [PDF](results/development_8lambda_mac/analysis/figures/A3_material_first_audited_view_large_development_0001__8l_n128.pdf) · [暖启动核查](results/development_8lambda_mac/analysis/RESULTS_SUMMARY.json)

|方法|全图 L2|内部 L2|背景 L2|IoU|末频未见发射|墙钟（秒）|
|---|---:|---:|---:|---:|---:|---:|
|Soft-CIE|.925|.919|.108|.000|.501|129.93|
|VL-CIE|.924|.918|.104|.001|.497|120.47|
|FH-CIE|.979|.978|.027|.000|.873|123.56|
|FH-VL-CIE|.982|.982|.021|.000|.905|130.04|

把两份已付低频暖材料分别复制给两条跳频臂，每条末频重放给 105 秒。两个固定暖材料配对共四条轨迹，按原始 r05 的候选计时均选中空气，末频留出误差 1.000。两份暖材料的公开末频训练误差为 1.092、1.166。对两份暖材料分别检验七个从 0.25 到 2 的统一幅度缩放，所有非零候选的训练误差仍高于 1.000。相同 128² 真粗网材料的公开训练误差为 .546。该幅度检验只使用已暴露的开发对象。 [第一份暖材料重放](results/development_8lambda_mac/fixed_from_fh_cie/paired_scores.json) · [第二份暖材料重放](results/development_8lambda_mac/fixed_from_fh_vl_cie/paired_scores.json) · [第一条幅度剖面](results/development_8lambda_mac/amplitude_fh_cie.json) · [第二条幅度剖面](results/development_8lambda_mac/amplitude_fh_vl_cie.json)

第一份暖材料重放还暴露了零材料抛光的计时问题。原余量判断把空气伴随也按一次全波求解计价。以 \(A(0)=I\) 计入实际的伴随费用后，相同 105 秒上限下两臂都完成可用的原 Maxwell 抛光，最终训练误差为 .947，未见源误差为 .947，全图 L2 为 .987，IoU 为 0。两条输出近于相同且均未达材料门槛。这项开发修复单独归档，正式反演从原封存 r05 运行。 [计时修正重放](results/development_8lambda_mac/fixed_from_fh_cie_air_reserve/paired_scores.json) · [正式 r05 代码](dispatch/code_r05.zip)

#### 固定暖初值的有失配与无失配对照

用同一份已付低频材料，从 2.5λ 跳到 8λ，在 Mac 上重放原 256²→128² 跨网格数据与 128²→128² 同网格控制。只替换末频复场的生成网格，材料、64 发 72 收合同、暖初值与 105 秒上限均配对。两份训练观测保留同一噪声方向，实际相对复噪声均为 6.0222%。128² 原方程生成覆盖全部原端口和独立发射，最大逐源相对残差为 \(3.13\times10^{-9}\)。在像素平均真材料上，两份无噪复场的训练和留出端口离散相对差分别为 .544129 与 .544215。 [同网格原正演回执](results/development_8lambda_same_grid/same_grid_data/forward/large_development_0001__8l.json)

|末频数据|跳频臂|全图 L2|内部 L2|背景 L2|IoU|训练复场误差|未见发射误差|墙钟（秒）|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|256²→128²|FH-CIE|.979|.978|.027|0|.874|.873|80.98|
|256²→128²|FH-VL-CIE|.979|.978|.027|0|.874|.873|80.81|
|128²→128²|FH-CIE|.975|.975|.039|0|.878|.880|81.05|
|128²→128²|FH-VL-CIE|.975|.975|.039|0|.878|.880|80.63|

固定暖材料在两个数据条件下的初始原训练误差均约 1.10。虚拟吸收产生了不同的 CIE 候选，四次逆解进入抛光时，已审计 CIE 候选的训练误差都仍高于空气的 1.000。四条轨迹从各自观测的空气候选完成三次合格原 Maxwell 抛光，于是同一观测的两条结果几乎重合。取消离散失配后，该低频初值与预算下的材料失败仍发生。训练复场误差的相位项仍占约七成，单频分解无法辨别跨频整周。留出值按各自观测的无噪复场归一。该控制仅用于开发域病因判别，正式恢复率使用全部原来的跨网格观测。 [四条实际重放与相位分解](results/development_8lambda_same_grid/COMPARISON.json) · [同色标 PNG](results/development_8lambda_same_grid/same_grid_control.png) · [PDF](results/development_8lambda_same_grid/same_grid_control.pdf)

以开发真材料的低通版本替代已付暖初值，重复上述四条逆解。高斯在低频双倍背景波数 \(2k_{\mathrm{low}}\) 的振幅响应为一半，对应 128² 上的宽度参数 4.80 格。这个先验起点本身已达到 L2 .349、内部 L2 .254、IoU .782。四条终点保留了大部分已知几何，L2 为 .366–.371、IoU 为 .758–.760，材料误差均较起点有所增大。其初始末频原训练误差为 1.005–1.008，终点降至 .738–.758。跨网格下两臂未见发射误差为 .769 和 .760，同网格为 .754 和 .754。暖初值中的几何信息显著影响本例恢复，场误差降低与材料精度提升仍需分别核验。该对照只用于诊断已知形状的吸引盆地，正式盲恢复分母仍由原主组构成。 [低通初值及其分数](results/development_8lambda_oracle_warm/oracle_warm.json) · [四条实际重放](results/development_8lambda_oracle_warm/COMPARISON.json) · [同色标 PNG](results/development_8lambda_oracle_warm/same_grid_control.png) · [PDF](results/development_8lambda_oracle_warm/same_grid_control.pdf)

#### 低频暖启的传播和材料网格

回到产生实际暖初值的 2.5λ。原 FH-CIE 与 FH-VL-CIE 的 50² 原训练误差为 .405 与 .382。相同两个已付粗材料按原双线性映射升到 128²，以同一低频复场重新审计，误差分别为 .405 和 .420，两个候选的排序翻转。低通真材料在 128² 的低频误差为 .686，说明这个公开残差对已付候选的局部排序可以试验，仍无法独立代表材料形状。 [低频 50² 原回执](results/development_8lambda_oracle_warm/LOW_OBJECTIVE.json) · [128² 原回执](results/development_8lambda_oracle_warm/LOW_OBJECTIVE_128.json)

把同一像素平均的 50² 真材料固定为 \(z\)，分别用 50² 原正演、128² 面积映射 \(Pz\) 与 128² 原双线性映射 \(Pz\) 正演。三种原带噪训练误差依次为 .384、.246、.296，128² 直接从细网像素平均真材料的原训练误差为 .083。令端口差的三项为 \(F_{50}(z)-F_{128}(Pz)\)、\(F_{128}(Pz)-F_{128}(m_{128})\)、\(F_{128}(m_{128})-Y_{256}\)，并以同一无噪细网观测范数归一。面积映射的三项范数为 .181、.187、.058，原双线性映射为 .130、.243、.058。各平方交叉项均为正，在该例会增强总偏差。提高低频传播精度只补偿其中一项，同一粗材料表示仍有显著偏差。 [复场差分解](results/development_8lambda_oracle_warm/LOW_DISCRETIZATION_DECOMPOSITION.json) · [50² 带噪及无噪训练端口](results/development_8lambda_oracle_warm/LOW_REFERENCE_50.npz) · [128² 原端口](results/development_8lambda_oracle_warm/LOW_REFERENCE_128.npz)

实际从零生成了一个合规的低频候选池。50² 分支的公共前缀给 25 秒，按原目标留两份不同的已付非零材料。两种选点在原 45 秒低频上限内评估同一池。细传播在 128² 审计同样两份升格材料，两臂均使用 50² 的原材料先验。前缀实测 20.06 秒，完成两次细网审计与选点共 31.13 秒。两个候选的粗网目标值为 .16017 与 .16431，细网改为 .17541 与 .17986，两次选点均选中第一份候选。该暖初值的材料 L2 为 1.079、IoU 为 .187，原高频训练误差为 1.155、未见发射为 1.150。两份候选在材料范数上的相对差为 1.9%。细网排序在这个实付候选池只改变了目标数值，暖初值仍未恢复。 [共同候选和两种原审计](results/development_8lambda_low_reranking/LOW_RERANK.json) · [暖初值的原高频及独立源评分](results/development_8lambda_low_reranking/WARM_SCORES.json)

#### 同一粗材料变量的细网伴随更新

保持 50² 材料向量 \(z\) 与其先验 \(R_{50}\)。令 \(P_h\) 为到传播网格的双线性升格加已知盘掩码，50² 分支取恒等。对 \(A=I-\operatorname{diag}(P_hz)G\)、\(E=B+GJ\)，使用

\[
\lambda=A^{-H}S^H\frac{M\odot(SJ-Y)}{\|M\odot Y\|_F^2},\qquad
\nabla_z\Phi_h=P_h^\top\sum_s \Re(\overline E_s\odot\lambda_s)+\nabla R_{50}(z).
\]

这里 \(M\) 为二值端口掩码。实际插值和掩码的转置内积误差为 \(1.11\times10^{-16}\)。小矩阵带源依赖掩码的原方程 Richardson 方向差分误差为 \(3.30\times10^{-13}\)。两臂在 2.5λ 上得到的粗材料变量梯度余弦为 .858。粗、细网原线性方向审计与伴随的导数绝对差分别为 \(5.74\times10^{-12}\) 和 \(2.99\times10^{-11}\)。 [独立数值自检](verification/low_lift_adjoint.json) · [两臂原伴随和切向回执](results/development_8lambda_low_adjoint/LOW_ADJOINT.json)

各臂均计入同一 20.06 秒已付粗暖启动，低频上限为 45 秒。完整切向步在 50² 共付 23.60 秒并完成一次原审计更新。128² 的追加正演、伴随及切向计算用去 23.83 秒，最后的原方程候选未赶上截止。沿用 TAP 的归一化梯度和回溯步长后，粗、细两臂各完成一步，共付 22.83 与 42.60 秒，各自低频训练误差由 .566 降到 .462、由 .592 降到 .528。细网暖材料的末频未见源误差从初始 1.150 降为 1.116，材料 L2 从 1.079 升为 1.082，IoU 从 .187 降为 .180。 [有预算的原方程回执](results/development_8lambda_low_adjoint_production/LOW_ADJOINT.json) · [末频暖初值盲源评分](results/development_8lambda_low_adjoint_production/WARM_SCORES.json)

两份暖材料随后各给 FH-CIE 和 FH-VL-CIE 同样的 105 秒末频预算。四条轨迹的 IoU 全为 0。原高频候选与 16 个独立发射均有物理合格回执。细网梯度改善了该暖候选的一部分端口预测，经过末频阶段未跨过材料恢复门槛。 [粗暖初值两臂回执](results/development_8lambda_low_adjoint_production/high_from_coarse/paired_scores.json) · [细暖初值两臂回执](results/development_8lambda_low_adjoint_production/high_from_fine/paired_scores.json)

|低频更新后的暖初值|末频方法|终点 L2|终点 IoU|未见发射误差|
|---|---|---:|---:|---:|
|50²|FH-CIE|.982|0|.905|
|50²|FH-VL-CIE|.982|0|.905|
|128²|FH-CIE|.979|0|.873|
|128²|FH-VL-CIE|.987|0|.947|

#### 低频等角入射的右端压缩

对均匀 64 发的离散角傅里叶基，令列正交矩阵 \(U\) 保留低阶模，\(W\) 为其正交补。记 \(D=XB\)，保留模求得 \(J_r\)，回投为 \(J_rU^H\)。失配向量恰为

\[
D-AJ_rU^H=DWW^H+(DU-AJ_r)U^H.
\]

两项在 Frobenius 内积下正交。按各发射源的右端范数归一，截断项的逐源上界为舍弃模右端范数之和除以 \(\sqrt{64}\) 与最小原始右端范数的乘积。以此选秩后，仍在原卷积上逐一核验全部 64 发的前向残差。共用接收掩码下，数据梯度的保留部分用 \(A^H\) 解投影后的 \(S^H R U\) 获得，其余项含全场角向尾部及残差角向尾部的乘积。该梯度的压缩层面是已测等角低频入射。正式 A2 的任意伴随右端依照原合同逐一核验。 [源码](probe_source_compression.py)

在该 2.5λ、128² 固定已付材料上，按秩规则保留 43 模。两次交换顺序的冷启动对照包含数据装入、原稀疏因子、角模投影、原逐源前向核验和材料数据梯度。全源耗时 16.64 与 16.76 秒，压缩耗时 11.54 与 11.43 秒，分别为 1.44 与 1.47 倍。压缩后的原 64 发最大相对前向残差为 \(5.81\times10^{-10}\)，原训练端口相对差为 \(8.02\times10^{-10}\)，允许材料域的数据梯度相对差为 \(6.02\times10^{-10}\)。两种处理在每个材料上各用一次稀疏因子。 [实际计时、误差与因子计数](results/development_8lambda_source_compression/SOURCE_COMPRESSION.json)

再从同一个已付粗暖初值，在同一 128² 传播网比较两条完整切向步，每臂均计上共同前缀 20.06 秒、总上限 45 秒。全源分支的候选原方程审计超过截止。角模分支在 41.16 秒完成合格且降目标的候选，低频目标 .17541→.13468，原训练误差 .592→.519。切向右端重新选秩，回投的全部原源最大切向残差为 \(1.48\times10^{-9}\)，非线性候选为 \(5.56\times10^{-10}\)。粗材料的全源梯度与角模梯度相对差 \(1.08\times10^{-9}\)。该候选的暖材料 L2 为 1.083、IoU 为 .181，独立末频发射误差为 1.138。这里实际跨过的是同预算的原方程更新能力门槛。 [同网格计时和逐源切向回执](results/development_8lambda_low_adjoint_angular/LOW_ADJOINT.json) · [暖材料与独立末频源](results/development_8lambda_low_adjoint_angular/WARM_SCORES.json)

上面两份暖材料各再给两种跳频 105 秒。全源暖材料所得两臂最终未见发射误差均为 .905。角模暖材料所得 FH-CIE 与 FH-VL-CIE 为 .905 和 .873。四个材料终点的 L2 为 .979–.982，IoU 均为 0。这一例的加速使更多候选通过了原低频物理审计，材料仍在错误盆地。 [全源暖材料末频](results/development_8lambda_low_adjoint_angular/high_from_fine_full/paired_scores.json) · [角模暖材料末频](results/development_8lambda_low_adjoint_angular/high_from_fine_angular/paired_scores.json)

固定对比度 1 填满公开盘，单凭角傅里叶失配的正交尾项，即可给出该嵌套角模在原 \(10^{-8}\) 逐源门槛的必要秩。三个低频 2λ、2.5λ、3λ 的必要秩分别为 37/48、41/64、47/72。三个末频 6λ、8λ、10λ 在该盘材料上均需保留全部采集发射模式。几何的有效自由度用于描述集中能量，严格的原方程误差还受到小尾项限制。 [公开盘各网格的原始角模尾范数](verification/angular_rhs_ranks.json)

#### 角模约束的低频候选生成

在同一 8λ 开发原测量上，从零材料检验缩小低频辅助电流源空间能否改善暖启。已有逐发观测权重 \(D=\operatorname{diag}(\|MY_s\|^{-2})\)，本例最大和最小权重之比 2.586。\(M\) 是各源共用的接收掩码。对保留的正交角模 \(U\)，将 \(U^HDU=Q\operatorname{diag}(h)Q^H\) 对角化。写 \(V=UQ\)、\(J=ZV^H\) 后，原数据项在这个子空间等于

\[
\tfrac12\|M(SZ-YDV\operatorname{diag}(h)^{-1})\operatorname{diag}(h)^{1/2}\|_F^2+C.
\]

变量无关的 \(C\) 只在比较目标绝对值时需要。更新采用上述逐模权重，接收可见电流从同一原初值变换。丢弃角模的电流为零，其入射场仍在原状态项中。共同入射权重为 \(w\) 时，材料步保留逐像素项 \(\tfrac12 w R_\beta(m_i)^2\|(B V_\perp)_{i,:}\|_2^2\)，用一个零电流入射列完成原闭式读出。换回全秩，四次双精度原更新的材料与电流相对差低于 \(2\times10^{-15}\)。锁定低秩后，电流以及材料方向有限差分的绝对差分别为 \(5.22\times10^{-14}\)、\(3.95\times10^{-14}\)。 [实现及数值核验](probe_modal_drafts.py) · [双精度回执](results/development_8lambda_modal_drafts/projection_check.json)

选最窄的对称角模集合，使盘内最坏像素的相对入射尾范数及观测矩阵的相对尾范数均不超过公开噪声 .06031。两个传播网格都选中 21/64 模，两个尾范数约 .03337 和 .04952。四条 Mac M4 实跑都给 45 秒上限，沿用阶段时序和低频反演的原 \(10^{-7}\) 逐源审计阈值。候选选点、伴随抛光和独立发射核验均使用原物理源。下面的非零候选数包含已经通过原频审计、目标未被挑中的候选。墙钟包括装入、角模准备、更新、审计与候选读回。 [原低频回执](results/development_8lambda_modal_drafts/LOW_RESULTS.json) · [封存暖材料评分](results/development_8lambda_modal_drafts/WARM_SCORES.json)

|低频网格|辅助源维数|更新|审计过的非零候选|原低频目标|墙钟 / CPU（秒）|总 2D FFT / LU|暖材料 L2 / IoU|暖材料末频留出|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|128²|64|152|1|.44696|20.73 / 20.58|61,666 / 1|.784 / .029|1.106|
|128²|21|408|2|.45623|24.36 / 24.19|56,625 / 2|.980 / 0|1.007|
|50²|64|1,312|25|.06294|38.97 / 37.81|590,458 / 25|1.111 / .198|1.155|
|50²|21|2,250|36|.06656|39.14 / 38.68|409,327 / 36|1.080 / .253|1.152|

四臂已选候选的原 64 发最坏残差低于 \(5.24\times10^{-9}\)。若对整个候选池统一另算 \(10^{-8}\) 门槛，128² 两臂非零合格数为 1、2，50² 为 17、19。用原端口数组重算四臂低频目标，与在线记录的最大绝对差 \(1.11\times10^{-16}\)，四个在线选点均为已审候选中的最小原目标。128² 缩小源空间后，暖材料变弱。50² 的 IoU 小幅上升，内部 L2 从 .588 升至 .606。所有暖材料均未达到恢复门槛。两条 128² 日程在截止前主动停止，复用了冻结的审计时间预留规则。末频重放采用同一每臂 105 秒合同。 [独立选点与残差复核](results/development_8lambda_modal_drafts/selection_verification.json)

|低频网格与辅助源维数|FH-CIE 终点 L2 / IoU / 末频留出|FH-VL-CIE 终点 L2 / IoU / 末频留出|
|---|---:|---:|
|128²，64|.822 / .023 / .983|.787 / .041 / .883|
|128²，21|.947 / .001 / .553|.942 / 0 / .526|
|50²，64|.982 / 0 / .905|.982 / 0 / .905|
|50²，21|.987 / 0 / .947|.982 / 0 / .905|

八条末频重放的 16 个独立源逐臂通过 \(10^{-8}\) 原残差，终点材料恢复为 0/8。名义 105 秒内实际逆解费用 75.80–95.31 秒。原训练候选按 \(10^{-7}\) 选择，细网全源的两个末频选点原逐源残差为 \(1.13\times10^{-8}\) 与 \(9.17\times10^{-8}\)。细网减少辅助源维数后，加耗臂的留出从 .883 降到 .526，目标内部 L2 从 .628 升到 .927。同色标显示变弱的材料形成了近似外轮廓，目标内部仍远低于真值。独立端口预测与材料恢复在该例给出不同排名。 [八条封存结果](results/development_8lambda_modal_drafts/HIGH_COMPARISON.json) · [同色标 PNG](results/development_8lambda_modal_drafts/high_replay.png) · [PDF](results/development_8lambda_modal_drafts/high_replay.pdf)

#### 复场奇异子空间的几何诊断

对 6λ 多环和 8λ Austria 类开发原复场分别作 SVD。用 \(\sigma_{\mathrm{noise}}(\sqrt{N_{Rx}}+\sqrt{N_{Tx}})\) 作截断尺度，以截断后的逆奇异值加权接收 Green 探针和入射探针，再对两个方向、两个频段取几何平均。该分数用于像素排序。离线以真材料半峰值轮廓计算 AP 和所有合法阈值的最高 IoU。它是有限矩阵的形状指标，未使用因子分解法对本收发配置的支撑刻画定理。 [有限孔径 GLSM 的原始适用条件](https://doi.org/10.1137/16M110112X)

|开发例|双频 BP AP|双频奇异子空间 AP|子空间等面积 IoU|子空间最佳阈值 IoU|
|---|---:|---:|---:|---:|
|6λ 多环|.310|.468|.316|.341|
|8λ Austria 类|.490|.619|.435|.504|

两例的排序改善仍低于材料所需的重叠度。对当前子空间图施加任意全局非降幅度映射，其二值支撑仍是原图的超水平集，因此最高 IoU 分别受 .341 和 .504 限制。这个上界只覆盖现有指标图的这类幅度映射。 [原指标分数](results/development_port_support/SUPPORT_SCORES.json) · [同色标 PNG](results/development_port_support/port_support.png) · [PDF](results/development_port_support/port_support.pdf) · [复算入口](probe_port_support.py)

#### 2.5→8λ 的原物理相位路径

追加 33 个无损频点，比较同一个已暴露低通真材料起点、从该起点得到的两条实际跳频终点及独立的像素平均真材料。16 个独立发射和 72 收的 1,152 个复场通道都留档。对所有原始逐源正演重新核验，最大相对残差为 \(9.83\times10^{-9}\)。同前一个 6λ 诊断，要求幅值稳定、相邻增量小于 \(\pi/2\)，同时以全频点和隔一点跟踪得到同一整周分支。 [原频扫回执](results/development_8lambda_oracle_phase/FREQUENCY_PHASE.json) · [粗网参考及四种材料的全部原复场](results/development_8lambda_oracle_phase_coarse_control/original_ports.npz)

当幅值门槛为参考峰值的 10% 时，四种材料共有 58 个通道可可靠跟踪，占末频参考能量 41.28%。两条实际跳频、暖初值和粗网真材料在这 58 条通道上均记录到零次分支偏移。把门槛先后改为 5% 和 20% 得到 62 和 50 条共同通道，同样观测到零次。两种跳频末端的未见发射复场误差为 .769 与 .760。当前 6λ 和 8λ 的可追踪通道结果分别为两臂同一次偏移及两臂同时无偏移，未提供独立的防相位缠绕证据。8λ 的其余端口能量仍保留在全复场误差，分支统计的结论限于可靠跟踪的子集。 [完整阈值敏感度](results/development_8lambda_oracle_phase_coarse_control/FREQUENCY_PHASE.json) · [频间相位 PNG](results/development_8lambda_oracle_phase_coarse_control/frequency_phase.png) · [PDF](results/development_8lambda_oracle_phase_coarse_control/frequency_phase.pdf)

#### 同一实估暖材料的中频／末频方向差

以已经封存的低频全源 50² 暖材料 \(m_0\) 为固定起点。在 128² 取 \(d=m^\star_{128}-m_0\)，沿 \(m_0+ad\) 时材料 L2 精确乘 \(1-a\)。先独立用未见的 16 发、72 收复场作离线方向诊断。对每个频率，以同一稀疏因子解原方程 \(AJ=XB\) 和切线 \(A\dot J=\operatorname{diag}(d)(B+GJ)\)，比较端口的半平方目标 \(\Phi_a=\|S J(m_0+ad)-Y\|_F^2/(2\|Y\|_F^2)\)。256² 真场和 128² 真材料场来自已保存的频间正演。所有新增前向、切线和四分之一步试验最坏原逐源残差低于 \(4.65\times10^{-10}\)。 [方向合同](results/development_8lambda_midband/PROTOCOL_ZH.md) · [原方程回执](results/development_8lambda_midband/DIRECTIONAL.json) · [原复场及切线](results/development_8lambda_midband/DIRECTIONAL_ARRAYS.npz)

|频率|参考复场|\(\Phi'_0\)|\(\Phi_0\)|\(\Phi_{.25}\)|
|---|---|---:|---:|---:|
|5.25λ|256² 原细网|−.972|.600|.584|
|5.25λ|128² 真材料|−1.027|.609|.588|
|8λ|256² 原细网|+.270|.667|.624|
|8λ|128² 真材料|−.059|.685|.633|

参考网格的改变使 8λ 局部导数翻号，5.25λ 在两套参考下都沿正确材料方向下降。8λ 初始导数为正的细网数据也在有限 .25 步后降到初值以下。该结果揭示这条真方向上局部的跨网格效应。盲三路线对照使用新采集的公开中频训练矩阵，原来这 16 个源始终独立。

沿材料盒内方向，用步长 \(4\times10^{-5}\) 的五点单边差分重算四个端口导数。差分与直接切线的最大绝对差为 \(8.63\times10^{-11}\)，四个符号一致。 [细差分原回执](results/development_8lambda_midband/finite_difference/DIRECTIONAL.json)

#### 真实中频的时间顺序对照

用同一已封存细材料在 256² 生成 5.25λ 的 64 发、72 收训练和独立 16 发复场。训练复噪声为 6%，原方程 80 个发射最大逐源残差 \(3.46\times10^{-10}\)，Mac 采集 31.76 秒。所有路线从同一份已付 38.97 秒的低频暖材料开始，原材料误差 1.111、IoU .198。三段时间上限为 45、45、60 秒，段间只传被选材料，每段重新维护原空气及完整物理审计。以下费用从读取末频和中频输入开始，包含全部原审计及输出读回。每个高频评估用与生成时同样的独立 16 发。 [细网采集回执](results/development_8lambda_midband/middle_generation.json) · [三路线原评分](results/development_8lambda_midband/PAIRED_SCORES.json)

|路线（M=5.25λ，H=8λ）|全图 L2|内部 L2|背景 L2|IoU|末频留出|墙钟 / CPU（秒）|总 2D FFT / LU|
|---|---:|---:|---:|---:|---:|---:|---:|
|H→H→H|.908|.903|.094|0|.613|94.39 / 93.50|207,905 / 8|
|M→H→H|.923|.919|.093|0|.567|88.00 / 87.17|208,309 / 8|
|H→M→H|.856|.844|.142|0|.671|97.07 / 96.15|208,837 / 8|

两条含中频路线均完成过非零中频更新，并以合格原高频暖材料进入下一段。先中频的路线使留出从 .613 降到 .567，内部 L2 从 .903 升到 .919。中频置于第二段时内部 L2 降到 .844，留出升到 .671。三条末频的独立场都通过 \(10^{-8}\) 原残差，材料恢复为 0/3。这个开发对象确实受频率次序影响，先走中频改善的是端口预测，未扩大本合同下的材料恢复。 [直接回执](results/development_8lambda_midband/direct/ONLINE.json) · [中频先行](results/development_8lambda_midband/intermediate_first/ONLINE.json) · [中频居中](results/development_8lambda_midband/intermediate_second/ONLINE.json)

在原 128² 反演网重新生成两个频带的复场，取直接和中频先行两臂复算。两臂复用同一暖材料、接收掩码、阶段上限和逐频配平的原复噪声方向。新中频两个网格的相对噪声均为 6%，归一化复噪声矩阵的最大逐元素差为 \(7.69\times10^{-17}\)。同网格直接与先中频两臂的全图 L2 为 .900、.936，内部 L2 为 .896、.930，IoU 均 0。各自在同网格留出上为 .608、.593。在共同 256² 留出上为 .7155、.7121，先中频的收益从跨网格实验的 .0451 降为 .0034。墙钟为 98.16 和 88.20 秒。离散失配改变了局部斜率和末频端口预测，去掉两个频带的失配后仍未恢复材料。 [同网格逐件回执](results/development_8lambda_midband/same_grid/PAIRED_SCORES.json) · [同色标 PNG](results/development_8lambda_midband/midband_routes.png) · [PDF](results/development_8lambda_midband/midband_routes.pdf)

真实暖材料及三个跨网格终点都完成了 2.5–8λ 的 33 点原无损扫频。16 发、72 收仍是全部路线都没用过的源。新增的原算子最坏逐源残差为 \(9.65\times10^{-9}\)，三个末频的留出误差与独立评分的差低于 \(5.6\times10^{-16}\)。10% 幅值门槛下的 57 条共同可靠通道占末频参考能量 41.11%，四份材料在该集合上均未越过主值切口。降至 5% 后共有 65 条，占能量 43.50%。直接和中频先行在同一条通道越过主值切口，占这组可靠通道能量 .485%，另外两份材料均无变化。中频先行的留出收益没有伴随该组共同通道的切口跨越减少。 [33 点逐源回执](results/development_8lambda_real_warm_phase/FREQUENCY_PHASE.json) · [相位曲线 PNG](results/development_8lambda_real_warm_phase/frequency_phase.png) · [PDF](results/development_8lambda_real_warm_phase/frequency_phase.pdf)

对角模重放的八个终点与中频顺序对照的五个终点，离线穷尽图像的全部非降全局幅度映射所能给的半峰支撑。前一组最高 IoU 为 .404，后一组为 .533，均低于 .70。几种方法都重建了相对弱的介质。即使给它们最有利的全局幅度校准，达到判据仍需要改变材料的空间分布。 [角模终点上界](results/development_8lambda_modal_drafts/HIGH_COMPARISON.json) · [中频终点上界](results/development_8lambda_midband/MATERIAL_RANK.json)

### 3→10λ 的独立内凹双腔对照

两频的 384² 正演已合格，最大逐源原残差为 \(8.72\times10^{-11}\) 和 \(9.93\times10^{-9}\)。实付 3λ 暖材料的 60² 训练复场相对误差为 .346，同一材料插值到 160² 后的 10λ 原训练误差为 1.324，空气对照为 1.000。两条末频重放共用这份暖图、72 发 96 收及各 180 秒 Mac CPU 限额，两条预测均已封存并完成同一组 16 个未见源评分。 [冻结开发合同](results/development_10lambda_cavity/PROTOCOL_ZH.md) · [细网正演回执](dataset_development/forward/large_development_0002__10l.json) · [实付暖启原审计](results/development_10lambda_cavity/paid_warm/receipts/large_development_0002__10l__n160__compliant__fh_cie.json)

|阶段或方法|全图 L2|内部 L2|背景 L2|IoU|原训练误差|留出清场误差|末频墙钟 / CPU 秒|FFT / LU / GMRES 源步|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|共享暖图|.945|.590|.738|.230|1.324|1.291|—|—|
|FH-CIE|.989|.989|.014|0|.906|.897|146.50 / 144.60|158,784 / 5 / 9,792|
|FH-VL-CIE|.989|.989|.014|0|.906|.897|146.47 / 144.55|159,074 / 5 / 9,792|

两条末频路线的材料和盲源复场逐元素一致。末频 CIE 各段更新数相同，前两段的有损材料与对应无损材料的相对差为 .77%、.68%。两臂各有两次 CIE 候选完成原训练审计，训练误差均在 1.298 以上。两条路线最终都从空气候选做相同原 Maxwell 抛光，留出原残差为 \(6.86\times10^{-10}\)。这个开发例中，虚拟吸收没有把共享暖图带入正确材料盆地。预算内的四次合格 CIE 候选都在零损耗末段。 [原盲评分](results/development_10lambda_cavity/shared_hop/paired_scores.json) · [同色标 PNG](results/development_10lambda_cavity/shared_hop/fixed_hop_materials.png) · [PDF](results/development_10lambda_cavity/shared_hop/fixed_hop_materials.pdf)

在这四个 CIE 候选上，辅助电流的训练误差只有 .0316–.0317，代回同一候选材料的原散射方程后为 1.298–1.300。辅助端口与该材料原端口的归一差为 1.291–1.293。设 \(A=I-XG\)，差值等于 \(SA^{-1}\bigl[J-X(B+GJ)\bigr]\)。这组数值测得状态缺口经过原算子和接收映射后的结果。像素平均的 160² 真材料在同一训练阵列的误差为 .770，留出 .747，说明同一材料重采样亦会造成显著模型差。 [复场原数组与交叉项回执](results/development_10lambda_cavity/components/PORT_COMPONENTS.json)

同一细网对象面积平均到 192² 后，使用完全相同的训练掩码、带噪复场和 16 个未见源。原训练误差从 160² 的 .770 降至 .669，留出从 .747 降至 .659。192² 的原逐源最大残差为 \(1.99\times10^{-9}\)，新算费用 55.70 秒。该开发对象上，电尺寸为 10λ 时增加材料网格减小了这两组端口的粗细网联合模型差。 [192² 逐源回执](results/development_10lambda_cavity/reference_192/PORT_COMPONENTS.json)

封存后另对两路前两段的四张实际退出图，各做一次 72 训练源与 16 盲源的原无损正演。四次最大逐源原残差为 \(9.97\times10^{-9}\)，离线合计 167.27 秒。两臂第 0 段的 L2 为 .941/.942、原训练误差 1.282/1.281、留出 1.259/1.257。第 1 段为 .943/.943、原训练误差 1.287/1.288、留出 1.262/1.262。四张图的内部 L2 为 .589–.592、IoU 为 .229–.233。早段退出图同样没有进入正确材料盆地。这些离线正演只用于诊断，在线候选和耗时按已封存回执。 [早段原核验逐源回执](results/development_10lambda_cavity/components_with_stage_exits/PORT_COMPONENTS.json)

设末频原端口为 \(F(m)\)，暖图为 \(w\)，像素平均真材料为 \(c\)，细网清场与噪声观测为 \(y_c,y\)。在记录到辅助电流 \(J_t\) 的检查点，\(SJ_t-y=[SJ_t-F(m_t)]+[F(m_t)-F(w)]+[F(w)-F(c)]+[F(c)-y_c]+[y_c-y]\)。逐项保存复值及两两实内积。辅助状态偏差包含普通 CIE 的状态不一致，真实材料运动单列。无损离线扫频取同一未见端口的预测 \(p\) 和粗网真材料响应 \(q=F(c)\)，跟踪 \(p\bar q\)、\(q\bar y_c\) 与 \(p\bar y_c\) 的连续角增量，按可靠通道验证相加。 [末频复场分解入口](audit_hop_components.py) · [频间相位分解入口](audit_frequency_phase.py)

33 个 3–10λ 原频点和像素平均真材料对照均已完成。原细场、三张固定图和粗网参照的逐源原残差均低于 \(10^{-8}\)。扫频末点两条路线的原端口与原独立评分区别小于 \(5.6\times10^{-15}\)。以 10% 幅值阈值，两端路线和暖图共同留有 90/1,536 个端口，占末频参考能量 44.75%。这些通道无主值切口跨越或整周跨度。5% 阈值的 93 个共同端口也无跨越，20% 时未留下共同端口。 [固定材料 33 点回执](results/development_10lambda_cavity/phase/FREQUENCY_PHASE.json) · [扫频图 PNG](results/development_10lambda_cavity/phase/frequency_phase.png) · [PDF](results/development_10lambda_cavity/phase/frequency_phase.pdf)

把像素平均真材料纳入 10% 共同集合后，89 个端口占末频能量 44.56%。共享暖图和相同终点相对粗真材的归一净转角绝对均值为 .070 和 .098 周，粗真材相对细场为 .029 周。逐通道带符号的两项相加误差不超过 \(2.02\times10^{-16}\) 周。场误差从暖图 1.291 降至终点 .897，材料 L2 反从 .945 变为 .989。本例的材料失效出现在可追踪相位没有跨越主值切口的情况下。 [角增量分解与逐源费用](results/development_10lambda_cavity/phase_coarse_reference/FREQUENCY_PHASE.json)

#### 较低起始频率能否改善 10λ 的暖材料

实付 3λ 暖图出现了“低频端口训练误差 .346、材料 L2 .945”的分离。复用同一个开发双腔，在 384² 补一份 1λ 原场，使第一窗的可能光程相差减小，同时保留较低频率的空间分辨率损失。新测量沿用 72 发、96 收和 16 个盲源。单次细网求解最大原残差为 \(1.77\times10^{-12}\)，CPU 墙钟 76.34 秒。另一份 3λ 复测基于已存清场，与 1λ 使用同一标准复噪声方向，各自按 6% 重新定标。两份归一复噪声的逐元素差不超过 \(8.93\times10^{-17}\)。 [实验合同](results/development_10lambda_start_band/PROTOCOL_ZH.md) · [新采集原回执](results/development_10lambda_start_band/ACQUISITION.json)

原方程空气态满足 \(DF_k(0)d=S_k\operatorname{diag}(d)B_k\)。首窗采用同一物理宽度平滑负梯度，投影至非负 ROI，按线性最优步长的一半与全步进行两次原方程验收。后一窗共用 60²、原 3λ 观测与 Soft-CIE 算法。原测重放、独立 3λ 复测与 1λ 首窗的预算均为每窗 33 秒。三路线封存后再比较抬升至 160² 的材料和原 10λ 未见源复场。 [复现入口](probe_low_start_frequency.py)

三条路线均已封存。1λ 首窗的平滑非负方向为零，因此传入同一 3λ 二窗的是空气。用原 3λ 复测时首步幅度约 .099，首窗原训练误差 .988。1→3λ 的二窗训练误差最低为 .468，但其 10λ 未见源误差最高为 1.342。三条暖图的 10λ 训练误差均高于空气，同时远离材料联合门槛。三个新增 10λ 原正演的最大逐源残差为 \(5.95\times10^{-9}\)。 [封存逐路线评分](results/development_10lambda_start_band/WARM_SCORES.json) · [同色标 PNG](results/development_10lambda_start_band/fixed_hop_materials.png) · [PDF](results/development_10lambda_start_band/fixed_hop_materials.pdf)

|首窗→次窗|160² 全图 L2|内部 L2|背景 L2|IoU|3λ 训练误差|10λ 训练误差|10λ 留出误差|Mac 墙钟 / CPU 秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|3→3λ|.900|.703|.561|.134|.531|1.283|1.263|25.14 / 24.83|
|3′→3λ|.921|.735|.555|.113|.519|1.251|1.231|23.79 / 23.49|
|1→3λ|.914|.711|.574|.147|.468|1.355|1.342|27.18 / 26.73|

同一平滑真材料方向与数据的空气态切线实相关系数为 1λ 的 −.265、3′λ 的 +.021。已有 384² 清场和真材料 Born 预测的相对差在两频分别为 3.38、10.91。降频减小了非线性修正相对清场的范数，仍可令当前宏观几何方向在空气处增加原目标。对 1λ 的 2,828 个 ROI 像素，原负梯度有 144 个为正。施加本对照的物理高斯宽度后为零。设 \(P\) 为 ROI 投影、\(H\) 为该对称高斯卷积，离线复算得 \(\max(PHP(-\nabla\Phi_1(0)))=-1.74\times10^{-5}\)（ROI 内）。故每个非零非负系数 \(v\) 产生的宏观材料方向 \(PHPv\) 在空气处的一阶导数为正，至少为 \(1.73\times10^{-5}\|v\|_1\)。该结论的材料方向限于固定的非负平滑锥。 [空气态梯度回执](results/development_10lambda_start_band/AIR_FIRST_ORDER.json)

取该锥内的真材料平滑方向设为 \(d\)，原目标在空气处沿 \(d\) 的导数为 \(+.7319164\)。步长 \(10^{-4}\) 的单边五点原方程差分与解析偏差 \(1.45\times10^{-11}\)。在 \(0.25d\) 上全目标为 .574891，高于空气的 .500000。在 \(d\) 上全目标为 .117385，训练和未见源误差为 .485 和 .482。四个非零幅度的原算子最大逐源残差为 \(2.13\times10^{-10}\)。这构成同一平滑锥中局部上坡但存在更低有限幅度解的离线见证。随后用公开复场的复反投影幅度生成候选方向，由原无损方程筛选固定的五个峰值。此开发重放沿用上述三条首窗合同，实际结果由封存回执裁定。 [原方程射线数据](results/development_10lambda_start_band/AIR_TRUTH_RAY.json) · [曲线 PNG](results/development_10lambda_start_band/air_truth_ray.png) · [PDF](results/development_10lambda_start_band/air_truth_ray.pdf)

公开数据的有限幅度试验确实跨过了 1λ 原目标的空气障碍。归一方向在空气的一阶导数为 \(+.4224\)。峰值 1 的原训练误差为 1.027，峰值 2 降至 .876，峰值 16 降至 .827 并被首窗选中。该首窗材料 L2 为 4.125，背景 L2 为 3.526。它进入 3λ 后，72 发全部到达 144 步上限，最大原残差 \(9.27\times10^{-7}\)，超过在线 \(10^{-7}\) 阈值。次窗从空气完成的低对比材料在 160² 上 L2 为 .784、内部 L2 .677、IoU .004，10λ 训练和未见源误差为 1.227、1.198。两条 3λ 对照在 \(1,2,4,8,16\) 的所有首窗候选上均保留空气。低频单带原目标的有限幅度收益没有形成合格的跨带材料。 [1λ 首窗和 3λ 传递原回执](results/development_10lambda_start_band/finite_amplitude/low_1_to_3/ONLINE.json) · [三路线独立评分](results/development_10lambda_start_band/finite_amplitude/WARM_SCORES.json) · [同色标 PNG](results/development_10lambda_start_band/finite_amplitude/fixed_hop_materials.png) · [PDF](results/development_10lambda_start_band/finite_amplitude/fixed_hop_materials.pdf)

在 3λ 以原 \(10^{-8}\) 阈值离线重算这五个 1λ 首窗候选，全部合格。原训练误差为 1.258、1.217、1.266、1.218、1.165，与空气 1.000 对照。峰值 16 的原留出误差为 1.169，同一候选的 \(1λ\) 与 \(3λ\) 两个归一原目标等权平均为 .51061，也是非零候选中的最低值。离线补足求解后，空气以 .50000 在 3λ 及等权双带比较均居首。这组失败同时包含在线原解的步数耗尽，以及已合格离线原目标对这条材料射线的拒绝。 [五个实算候选与独立复场](results/development_10lambda_start_band/TRANSFER_POOL.json)

#### 保持初值幅度投影的空间修正

取同一 1λ 射线上按原付费顺序第一个优于空气的候选，峰值为 2，取得时已付 2.476 秒。在同一 60² 材料变量上，两频各计算一次原前向和复用数值因子的伴随，公用实际开销 6.461 秒。数据梯度为 \(g_1,g_3\)，共用先验梯度为 \(r\)。令 \(Q\) 为 ROI 内对初值 \(m_0\) 正交的投影，使用 \(-Q(g_3+r)\)、\(-Q[(g_1+g_3)/2+r]\) 及满足 \(g_1^Td\le0\) 的 3λ 投影方向，另付同两步长的统一幅度对照。横向图满足 \(\langle m-m_0,m_0\rangle=0\)，已付方向检查最大内积误差 \(2.23\times10^{-13}\)。所有候选仍按同一个原双频目标选择。受限方向与纯 3λ 横向方向实际相同，共用已付解。 [冻结对照](results/development_10lambda_two_band_geometry/PROTOCOL_ZH.md) · [原训练场与付费回执](results/development_10lambda_two_band_geometry/ONLINE.json)

|已付选点|1λ 原训练误差|3λ 原训练误差|双频全目标|160² 全图 L2|内部 L2|背景 L2|IoU|10λ 留出|追加墙钟 秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|共享初值|.876|1.217|.562|.779|.642|.442|0|1.274|—|
|统一幅度|.845|1.130|.497|.787|.686|.387|0|1.216|5.08|
|3λ 横向|.793|1.082|.450|.756|.622|.430|0|1.268|4.42|
|两带等权横向|.764|1.109|.454|.744|.612|.423|0|1.270|4.40|

横向更新使原双频目标低于空气，且比同等步长的幅度对照恢复了更多内部对比度。全部 10λ 原审计的逐源残差低于 \(10^{-8}\)。最小 10λ 原训练误差仍为 1.249，材料 IoU 均为零。 [材料与独立复场评分](results/development_10lambda_two_band_geometry/SCORES.json) · [同色标 PNG](results/development_10lambda_two_band_geometry/fixed_hop_materials.png) · [PDF](results/development_10lambda_two_band_geometry/fixed_hop_materials.pdf)

封存后取向面积平均真图靠近的横向方向 \(d^\star=Q(m^\star-m_0)\)。同一原切线在带噪实测数据上的归一数据项导数为 1λ 的 −.797、3λ 的 −.948。换作同网格真材料的无噪参考则为 −.798、−1.019。3λ 的粗细离散差和噪声分别贡献 +.0732、−.00220。切线与原伴随最大差 \(4.09\times10^{-10}\)。已付六个试点换参考后，目标增减符号在两个频带均保持。两带等权方向与 \(d^\star\) 的余弦 .509，3λ 横向为 .363。当前点的两带数据在一阶支持该真几何方向。单步空间修正改善了局部连续材料误差，留给 10λ 的可用暖材料仍有缺口。 [切线、逐试点复数差与独立评分](results/development_10lambda_two_band_geometry/SCORES.json)

#### 继续原双频迭代后的 10λ 入口

两臂从同一个实付峰值 2 开始，共用 60²、实盒、原先验和照明对角缩放。每一个试点都付两频原正演，每次方向都付两频真正伴随。两臂的不同之处在于使用原 3λ 或等权双频目标形成方向并筛选下降。各接受九步。总预算 66 秒含取得初始材料的 2.476 秒。两臂最后接受时的总墙钟为 65.10 和 58.91 秒。后台作业返回为 66.075 和 66.041 秒，延迟已计入实际墙钟，最终候选均已在 66 秒内支付。 [两臂同合约](results/development_10lambda_two_band_geometry/iterative/PROTOCOL_ZH.md) · [独立评分](results/development_10lambda_two_band_geometry/iterative/SCORES.json)

|目标|1λ 原训练|3λ 原训练|两频全目标|160² 全图 L2|内部 L2|背景 L2|IoU|10λ 原训练|10λ 留出|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|3λ|.830|.659|.280|.835|.696|.463|.100|1.241|1.217|
|等权 1λ/3λ|.655|.660|.216|.770|.630|.442|.190|1.223|1.217|

每臂的追加迭代均建 28 个 LU 因子，计入原伴随和失效或超时的尝试。纯 3λ 为 174,270 次二维 FFT、64,296 个 GMRES 源步，等权两带为 175,134、64,656。首窗种子与离线 10λ 核验另有原回执。低频联合数据改善总体和内部材料误差以及重叠度，两个 10λ 原训练残差仍高于空气，独立源误差近乎相同。 [纯 3λ 真实账本](results/development_10lambda_two_band_geometry/iterative/three/ONLINE.json) · [等权两带真实账本](results/development_10lambda_two_band_geometry/iterative/equal/ONLINE.json) · [同色标 PNG](results/development_10lambda_two_band_geometry/iterative/fixed_hop_materials.png) · [PDF](results/development_10lambda_two_band_geometry/iterative/fixed_hop_materials.pdf)

#### 同一个 60² 材料在 10λ 的高网格原切线

固定上一实验封存的等权双频 60² 终点 \(z\) 和方向 \(z_{60}^\star-z\)。两种传播网格均使用同一 16 个未见发射与 96 个接收，按原细网清场能量归一。三个对照分别用同一个 60² 参数抬升出的真场、从 384² 直接面积平均到传播网格的真材场、384² 原清场。同一原场变化与三套参考逐项做带符号的复内积。 [同材料空间合同](results/development_10lambda_two_band_geometry/high_direction/PROTOCOL_ZH.md) · [原前向、切线和非线性试点](results/development_10lambda_two_band_geometry/high_direction/HIGH_DIRECTION.json)

|10λ 传播网格|同 60² 空间参照斜率|直接投影真材场斜率|原细网清场斜率|原细场半平方误差，初始→四分之一步|全图 L2，初始→四分之一步|
|---|---:|---:|---:|---:|---:|
|160²|−.190|+.058|+.205|.741→.763|.770→.590|
|192²|−.196|−.083|+.176|.741→.765|.771→.592|
|384² 离线传播对照|−.444|−.247|−.247|.740→.768|.773→.596|

材料方向在两个传播网格的同 60² 表示参考下均是原数据项下降方向。改用原细网清场后，两格的真实方向导数均为正。160² 的斜率增量分别为材料投影差 +.248、换为原细场 +.147，192² 对应 +.113、+.259。三个复数项的最大相加误差低于 \(10^{-12}\)。四分之一步在两个网格均造成原清场误差上升，材料重叠度却从约 .190 增到 .455/.454。该对照将高频原数据方向和改善材料的方向真正分开。离线有限步沿已知真材料方向，实际反演仍由已付原观测决定。 [原三套参照和实际复数斜率](results/development_10lambda_two_band_geometry/high_direction/HIGH_DIRECTION.json)

对两种网格、三套参照各做步长 \(4\times10^{-5}\) 的单边五点差分核验，六个最大原方向导数差中最大为 \(2.23\times10^{-10}\)。全部新增原正演与原切线的最大逐源残差 \(3.02\times10^{-14}\)。 [差分逐源回执](results/development_10lambda_two_band_geometry/high_direction/HIGH_DIRECTION_DIFFERENCE.json)

换用 384² 原生成网格传播同一份 60² 参数，原清场方向斜率变为 −.247。方向恢复后，\(1/4\) 步的曲率项仍使原留出目标上升。四个原波动方程审计的逐源残差最大为 \(8.97\times10^{-10}\)，离线计算用时 133.38 秒。 [原生成网格传播核验](results/development_10lambda_two_band_geometry/high_direction/HIGH_DIRECTION_FINE_CONTROL.json) · [三网格方向图 PNG](results/development_10lambda_two_band_geometry/high_direction/held_direction.png) · [PDF](results/development_10lambda_two_band_geometry/high_direction/held_direction.pdf)

分开初始端口和切线的误差。以 \(p_h,\dot p_h\) 表示各格在同一暖图的原端口及切线，\(h=384\) 时为对应细格。相对细格的斜率差可写成 \(\Re\langle\dot p_h,p_h-p_{384}\rangle\) 加 \(\Re\langle\dot p_h-\dot p_{384},p_{384}-y\rangle\)，共同除以原清场能量。160² 两项为 −.080、+.533，192² 为 +.751、−.327。若只加暖图处的常量端口修正 \(p_{384}-p_h\)，则 192² 的斜率由 +.176 变为 −.575，160² 仍为 +.285。两格修正后的四分之一步目标分别为 .872 和 .815，均高于共同暖图 .740。端口锚定可在这个 192² 方向上修正局部符号，有限步仍须用原方程验收。 [暖状态与切线的实际复数分解](results/development_10lambda_two_band_geometry/high_direction/PROPAGATION_COMPARISON.json)

再固定 \(t=1/64\) 沿同一离线真材料方向进行有限步比较。三格沿用同一原 16 发和 96 收，数据为原细网清场。数值均为原留出半平方目标的变化。

|传播网格|原目标的一阶预测|原目标实测|固定场偏移后的一阶预测|固定场偏移后实测|
|---|---:|---:|---:|---:|
|160²|+.00320|+.00425|+.00446|+.02508|
|192²|+.00275|+.00329|−.00898|+.01113|
|384²|−.00387|+.00021|—|—|

三次原前向的逐源残差最大为 \(6.24\times10^{-9}\)，Mac 实耗合计 41.02 秒。192² 的固定场偏移在这个有限步越过了局部下降区间，原细网传播的同一步也略微上升。进一步的在线机制对照固定两臂各一步，方向只由原 72 发带噪端口与公开传播模型产生，细网原方程负责选点，封存后独立 16 发复评。 [小步原逐源回执](results/development_10lambda_two_band_geometry/high_direction/SMALL_STEP.json) · [两臂前置合同](results/development_10lambda_two_band_geometry/field_offset/PROTOCOL_ZH.md)

#### 10λ 固定场偏移的单步盲算

从同一 60² 暖材料出发，未校正臂和场偏移臂都用 192² 原伴随提出一步。两臂共用原 72 发×96 收带噪训练场和同一因子，实际最大材料改变量固定为 1/128。暖点的两个网格训练目标只差 .00039，在共同观测能量归一后，复场差的范数却是 .293。两条梯度的余弦为 .374，两条实际位移的余弦为 .349。复用的材料提升及伴随通过内积和数值方向核验，偏差分别为 \(1.11\times10^{-16}\) 与 \(3.30\times10^{-13}\)。 [推导与步长合同](results/development_10lambda_two_band_geometry/field_offset/PROTOCOL_ZH.md) · [两个已封存方向与原方程回执](results/development_10lambda_two_band_geometry/field_offset/ONLINE.json)

|60² 材料|384² 带噪训练目标|16 发留出相对误差，清／噪|全图 L2|内部 L2|背景 L2|IoU|
|---|---:|---:|---:|---:|---:|---:|
|共同暖材料|.745897|1.216767 / 1.216641|.773014|.632584|.444294|.188720|
|未校正步|.741577|1.213371 / 1.213232|.772978|.632547|.444285|.188758|
|固定场偏移步|.742550|1.214274 / 1.214167|.772930|.633091|.443426|.188151|
|384² 原伴随步|.740786|1.212872 / 1.212729|.772903|.632562|.444131|.188751|

两个候选均通过了训练时的 384² 原方程验收，之后才使用独立 16 发及材料真值评分。未校正步的模型预测变化为 −.004377，实测 −.004320。场偏移步预测 −.022436，实测 −.003346，且目标内部误差和 IoU 略微恶化。相同分母下，两试点的训练清场变化为 −.004310 和 −.003328，噪声贡献分别为 −\(9.72\times10^{-6}\) 和 −\(1.80\times10^{-5}\)。在该份噪声上两臂的胜负在清场复评中保持。这个开发双腔体的两条步都留在低 IoU 高原响应误差区。 [清噪分解、盲评分及逐源回执](results/development_10lambda_two_band_geometry/field_offset/SCORES.json)

两臂共同实验用 Mac 墙钟 465.11 秒、CPU 458.90 秒，另有已付 66.04 秒暖启和两臂封存后的 93.04 秒离线盲审计。一次 384² 暖点训练正演耗 124.00 秒，两个细网训练试点分别耗 123.92 秒和 122.82 秒。原前向和伴随的最大逐源相对残差为 \(9.87\times10^{-9}\)。 [已付费用及选点](results/development_10lambda_two_band_geometry/field_offset/ONLINE.json)

384² 原暖点前向完全重现此前的训练复场。用同一次因子计算 72 个原伴随后，未校正步的实际细网线性变化为 −.004299，场偏移步为 −.003400。场偏移步相对模型预测的差可拆为切线误差 +.019037 和有限步曲率 +.0000535。暖点前向 122.28 秒，原伴随 158.38 秒。逐源伴随最大原残差为 \(2.38\times10^{-10}\)。第三条 384² 原梯度试点沿用 1/128 最大位移，预测变化 −.005121，原目标实测 −.005110。它以 417.27 秒 Mac 在线墙钟和 35.47 秒独立评分时间，取得三步中最低的训练和清噪留出误差，IoU 仍为 .189。共同 66.04 秒暖启另计。 [切线分解](results/development_10lambda_two_band_geometry/field_offset/fine_tangent/TANGENT.json) · [原梯度步回执](results/development_10lambda_two_band_geometry/field_offset/fine_tangent/ONLINE.json) · [独立源与材料评分](results/development_10lambda_two_band_geometry/field_offset/fine_tangent/SCORES.json)

固定未校正步和细网原梯度步，再按同一 60² 工作传播模型各算 1λ 和 3λ 两次原前向。以固定复场差沿自身方向的噪声标准差为单位，1λ、3λ 分离幅度为 1.15 和 4.30，联合为 4.45。在 384² 原传播的 10λ 上，同两候选的幅度为 25.74，复用已有端口。细网原梯度步降低 10λ 训练和独立源误差，3λ 的工作模型训练目标由 .218026 升至 .218500。当前低频工作模型也能看到这对材料的差异，超过预定的低频幅度门槛 1。四次新增低频正演共付墙钟 6.46 秒，原相对残差最大 \(9.98\times10^{-9}\)。 [跨频辨识合同](results/development_10lambda_two_band_geometry/field_offset/band_discrimination/PROTOCOL_ZH.md) · [原端口分离与资格](results/development_10lambda_two_band_geometry/field_offset/band_discrimination/BAND_DISCRIMINATION.json)

从暖图出发可离线界定一步的材料上限。双线性抬升的权重为非负，可把实际盒内的上下界分别抬升，得到每个细网像素的必含区间。以原 IoU 阈值 2.75，区间上端筛选可能重叠的像素，区间下端筛选必然进入并集的像素。用逐像素到区间的距离下界再约束两种 L2。在 1/128 最大位移内，IoU 至多 **.19143**，全图 L2 至少 **.77061**，内部 L2 至少 **.63109**。单调区间界给出从同一暖点达到正式材料门槛的必要最大位移至少 1.38852，约为本次步幅 178 倍。这个界适用于该暖材料的全部合法同表示候选。 [材料盒界及阈值](results/development_10lambda_two_band_geometry/field_offset/MATERIAL_ENVELOPE.json)

#### 同一 60² 暖图的低频曲率和几何通路

复用原 1λ、3λ 的 72 发与 96 收，在同一已付 60² 暖图上重算入射总场与 96 个接收原伴随。比较同一 Gauss–Newton 二次曲率的精确对角和全曲率，共用原梯度、材料盒、历史先验和四次原方程试点。两频严格方向差分误差最大 \(7.53\times10^{-14}\)，实内积的伴随误差最大 \(1.39\times10^{-17}\)。全曲率内层到 60 次上限，实际原方程验收了半步，最大材料改变量 1.25、圆域 RMS .636。对角的四个已付试点均升高原目标，返回同一暖点。 [方法、合同与公式](results/development_10lambda_low_curvature/PROTOCOL_ZH.md) · [差分、方向及逐源原回执](results/development_10lambda_low_curvature/ONLINE.json)

|同一材料网格|等权低频原目标|1λ / 3λ 未见发射清场相对误差|全图 L2|内部 L2|IoU|
|---|---:|---:|---:|---:|---:|
|暖图／对角候选|.216086|.6544 / .6635|.7730|.6326|.1887|
|全曲率候选|.157736|.5619 / .5607|.7945|.6235|.2576|

对角臂在 2.5 最大步的全模型二次项为 37.17，自身对角二次项只为 .262，两者共用同一阻尼与先验曲率上界。全曲率臂的全模型二次项为 .0710。单步把真实低频原目标降了 27.0%，两带独立源误差均下降，背景误差使全图 L2 上升。共同曲率和差分加两臂原试点共付 Mac 墙钟 66.38 秒，之前暖启 66.04 秒另计，独立评分 8.72 秒。 [独立源及材料评分](results/development_10lambda_low_curvature/SCORES_60.json) · [同色标 PNG](results/development_10lambda_low_curvature/fixed_hop_materials.png) · [PDF](results/development_10lambda_low_curvature/fixed_hop_materials.pdf)

随后只在离线沿同 60² 空间的暖图到面积平均真材移动。下表固定五个位置，传播仍用工作 60²，原观测来自 384²。半程的材料指标均已越过材料门槛，联合原目标仍高于暖图。该段 1λ 的原训练场持续改善，3λ 的原场先恶化，四分之三处开始使联合目标低于暖点。

|走向同表示真材的比例|最大材料位移|1λ 原训练误差|3λ 原训练误差|联合原目标|全图 L2|IoU|
|---|---:|---:|---:|---:|---:|---:|
|0|0|.655|.660|.216|.773|.189|
|1/4|1.340|.482|.941|.279|.596|.454|
|1/2|2.680|.312|1.070|.311|.422|.811|
|3/4|4.020|.156|.847|.185|.262|.947|
|1|5.361|.061|.339|.030|.159|.976|

令 \(\Phi_f\) 为各频的半平方相对原场误差，\(R\) 为共同正则。将 3λ 权重设为 \(w\) 后，同一试点相对暖点的目标变化为 \(\Delta\Phi_1+w(\Delta\Phi_3-\Delta\Phi_1)+\Delta R\)。沿上述离线路径，四分之一与半程节点要低于暖点，分别要求 \(w<.3045\) 与 \(w<.3184\)。这些阈值只比较已测节点与同一暖点。

精确原切线把原复场残差分成有限终点误差、非线性余项与有符号交叉项。半程的 3λ 项按原观测能量归一分别为 1.145、5.362、−1.105，三者与线性预测的差低于 \(2\times10^{-14}\)。1λ 对应 .0975、.0650、+.0685。这给出当前工作传播中两频响应冲突的尺度。 [五点真实端口与独立源](results/development_10lambda_low_curvature/TRUTH_PATH_60.json) · [复数余项分解](results/development_10lambda_low_curvature/PATH_TANGENT_60.json)

384² 原生成网格上，同一 60² 材料参数、带噪训练场和独立发射逐数组一致。三处真实目标为 .216038、.307783、.009853。半程的独立源误差在 1λ 由 .6532 降至 .3085，在 3λ 由 .6627 升至 1.0653。半程若要低于原暖点，3λ 权重需低于 .3211。该节点的两频冲突在原生成网格仍存在。六个原前向各含 72 个训练发射和 16 个独立发射，最大逐源相对残差 \(8.67\times10^{-9}\)，Mac 共付 583.38 秒。 [384² 配对原始回执](results/development_10lambda_low_curvature/TRUTH_PATH_384.json) · [路径 PNG](results/development_10lambda_low_curvature/low_band_geometry_path.png) · [PDF](results/development_10lambda_low_curvature/low_band_geometry_path.pdf)

#### 延后 3λ 的暖材料首次达到几何门槛

两条 90 秒路线从同一已付 60² 暖图出发并使用相同全曲率和材料盒。等权路线完成六次更新，联合低频目标降到 .03886，材料误差升至 .837。延后路线先用公开 1λ 端口，第二次接受的材料首次达到三个材料门槛。四个原试点全部结算时已付新增 12.61 秒，加共同暖启总计 78.65 秒。第五次接受的材料使 1λ 训练相对误差 .059810 越过测量噪声门 .059855，在线候选由原方程和带噪训练端口决定。 [噪声门合同](results/development_10lambda_low_curvature/delayed_band/PROTOCOL_ZH.md) · [封存后的逐步材料指标](results/development_10lambda_low_curvature/delayed_band/ACCEPTED_GEOMETRY.json) · [轨迹 PNG](results/development_10lambda_low_curvature/delayed_band/warm_geometry_over_time.png) · [PDF](results/development_10lambda_low_curvature/delayed_band/warm_geometry_over_time.pdf)

|已封存暖启路线|实际新增墙钟|全图 L2|内部 L2|IoU|1λ / 3λ 独立源清误差|10λ 原工作网独立源清误差|
|---|---:|---:|---:|---:|---:|---:|
|等权两频|90.15 s|.837|.637|.367|.2268 / .3166|1.1818|
|延后 3λ|36.40 s|.396|.327|.795|.0032 / .7748|1.0178|

加入 3λ 后，延后路线的四个真实原试点均降低联合目标，1λ 误差都回升到噪声门以上，实际退出材料保持此前的 1λ 终点。两臂共同的盲评分实耗 57.27 秒，三个频率的原方程逐源残差最大 \(4.89\times10^{-9}\)。此单个开发例的材料恢复已证实，移至 10λ 原工作网时独立源误差仍为 1.018。两份暖材料均已抬升至 160²，以每条 180 秒的共同末频预算分别试原 FH-CIE 与 FH-VL-CIE。四条轨迹封存后再评审几何能否保住。 [三频独立源评分](results/development_10lambda_low_curvature/delayed_band/SCORES.json) · [同色标 PNG](results/development_10lambda_low_curvature/delayed_band/fixed_hop_materials.png) · [PDF](results/development_10lambda_low_curvature/delayed_band/fixed_hop_materials.pdf) · [末频重放合同](results/development_10lambda_low_curvature/delayed_band/high_hop/PROTOCOL_ZH.md)

#### 10λ 原目标将空气排在合格暖图之前

把两个暖图 160² 原训练预测分别对同网格真材清场、384² 原真材清场和实际带噪场比较。下表是暖图减精确空气的半平方相对场误差，始终除以同一个原带噪训练能量。正数意味着该参考下空气的场误差更低，暖图的非负正则会继续扩大差距。全部复场及 72 发、96 收和独立 16 发编号复用已封存原回执，分解未调用新正演。

|暖材料|160² 真材清场|384² 真材清场|原带噪训练场|
|---|---:|---:|---:|
|1λ 优先|+.040006|+.044664|+.045544|
|1λ 与 3λ 等权|+.187223|+.207686|+.208279|

1λ 优先暖图的训练预测幅值范数是观测的 1.052 倍，实相关 .483。原相对误差平方中的幅值差项为 .268，端口相位差项为 .823。原独立清场上，1λ 优先暖图相对空气的半平方差为 +.01795，换为同网格真材清场时为 +.05200。三套参考对这份 160² 暖图与空气的排序一致。 [原复场分解与 Gram 交叉项](results/development_10lambda_low_curvature/delayed_band/high_audit/WARM_FIELDS_160.json) · [固定候选审计合同](results/development_10lambda_low_curvature/delayed_band/high_audit/PROTOCOL_ZH.md)

实际把同一 60² 1λ 优先暖材直接映射至 384²，观测、72 个训练源和 16 个独立源逐数组保持。原训练目标从 160² 的 .545546 变成 .549806，两个网格的精确空气目标均为 .500000。独立源清场误差从 1.01779 变成 1.01930。细格原前向付 Mac 墙钟 103.82 秒，88 个原右端最大相对残差 \(2.46\times10^{-10}\)。提高传播精度后，这一固定暖图仍排在空气之后。此前在同 384² 传播另算的 60² 面积平均真图，对同一 16 发原清场的误差为 .673。该数值是指定材料投影的原响应误差。 [384² 同材料暖点完整原回执](results/development_10lambda_low_curvature/delayed_band/high_audit/FINE_WARM.json) · [同表示真图细格对照](results/development_10lambda_two_band_geometry/high_direction/HIGH_DIRECTION_FINE_CONTROL.json)

#### 10λ 末频保住了低频几何

四条原 72 发×96 收末频轨迹全部封存后，以同一 160² 像素平均真材及独立 16 发复算。1λ 优先暖图在 160² 重评为 L2 .3848、内部 .3212、IoU .7972。原 10λ 暖点目标 .545546 高于空气 .500000。两种方法各产生三份过材料门槛的新付费候选，均在真实原观测下将最后一份选为终点。两条路线的 CIE 阶段退出图也始终通过材料门槛。 [全 21 个已付候选](results/development_10lambda_low_curvature/delayed_band/high_audit/PAID_HIGH_CANDIDATES.json) · [物理目标与几何 PNG](results/development_10lambda_low_curvature/delayed_band/high_audit/paid_10lambda_field_geometry.png) · [PDF](results/development_10lambda_low_curvature/delayed_band/high_audit/paid_10lambda_field_geometry.pdf)

|暖图／末频方法|全图 L2|内部 L2|背景 L2|IoU|原训练相对误差|独立源清／噪相对误差|Mac 末频秒|
|---|---:|---:|---:|---:|---:|---:|---:|
|1λ 优先／FH-CIE|.3820|.3155|.2154|.7913|.9637|.9399 / .9422|134.98|
|1λ 优先／FH-VL-CIE|.3818|.3154|.2152|.7909|.9634|.9395 / .9418|136.55|
|等权两频／FH-CIE|.9809|.9807|.0231|.0000|.9987|.9723 / .9736|136.66|
|等权两频／FH-VL-CIE|.9890|.9890|.0141|.0000|.9062|.8967 / .8970|143.15|

同一 180 秒末频上限下，1λ 优先暖图的两条路线都从已达标材料入场，最终继续达标。相对同臂最佳不过门候选，真实目标优势分别为 .03562 和 .03597。控制组的 11 个已付候选均未达到材料门槛，其有耗终点的原训练目标 .41061 低于另两条达标路线的 .464 左右，独立源相对误差也最低。仅按场误差在这四条路线间择优会选中近空气图。1λ 优先路线的有耗与无耗结果只相差约 .0004 的独立源误差和 .0004 的 IoU。证据来自同一个开发材料。 [全端口重新核验、FFT／LU／GMRES 和实付时间](results/development_10lambda_low_curvature/delayed_band/high_audit/REPLAY_TERMINALS.json)

1λ 优先两臂含 66.04 秒共同前缀、实际 36.40 秒低频暖启和末频预测文件写入，分别为 237.45、239.05 秒。两臂共同独立评分另付 19.01 秒。所有已付训练候选均通过 \(10^{-8}\) 原残差，终点独立 16 发最大逐源原残差为 \(2.85\times10^{-9}\)。本例提供 10λ 跨网格、同机共同上限下的材料恢复正例。正式多物体批次继续按冻结的频率和方法运行。 [1λ 优先同色标 PNG](results/development_10lambda_low_curvature/delayed_band/high_hop/one_first/fixed_hop_materials.png) · [PDF](results/development_10lambda_low_curvature/delayed_band/high_hop/one_first/fixed_hop_materials.pdf) · [等权暖图同色标 PNG](results/development_10lambda_low_curvature/delayed_band/high_hop/equal/fixed_hop_materials.png) · [PDF](results/development_10lambda_low_curvature/delayed_band/high_hop/equal/fixed_hop_materials.pdf)

#### 两件独立材料的固定复验

在新增观测前，固定 10λ 开发编号 0003 非均匀体与 0004 多环体。两件取相同材料峰值 5.5，原观测标称噪声分别为 7.5% 与 9%。两件的原 3λ、10λ 和补采 1λ 均已在 384² 完成逐源原方程审计，所有逐源最大相对残差不超过 \(9.82\times10^{-9}\)。六条新增观测登记含两份各自的 3λ 噪声复测视图。 [预登记合同](results/development_10lambda_replication/PROTOCOL_ZH.md) · [固定分母与阈值](results/development_10lambda_replication/CONTRACT.json) · [观察登记](publication/catalog/OBSERVATIONS.csv)

复验沿用 0002 的带噪 1λ 首胜初值、66 秒共同前缀、双路线各 90 秒及四条各 180 秒的末频合同。两件的八条末频轨迹都封存后才打开材料与原留出。两件首胜的合法初值峰值均为 1，原目标分别为 .259622 和 .146702。1λ 优先臂分别耗时 23.22、32.24 秒，带噪相对训练误差分别降至 .07480、.08963，均达到公开噪声线 .07483、.08965。两件的 3λ 联合试点都触发噪声门，实际末频采用保留的 1λ 材料。 [0003 暖启](results/development_10lambda_replication/cases/large_development_0003__10l/delayed_band/one_first/ONLINE.json) · [0004 暖启](results/development_10lambda_replication/cases/large_development_0004__10l/delayed_band/one_first/ONLINE.json)

材料在 384² 暖图、160² 暖图及两种 160² 末频输出都过门的比例，1λ 优先为 1/2，等权为 0/2。下表括号依次为全图 L2、内部 L2、IoU。末频列分别含 FH-CIE、FH-VL-CIE。独立发射使用原 16 源、96 收的清复场。 [完整材料、带噪留出及实付成本](results/development_10lambda_replication/REPLICATION.json) · [48 个候选的原目标和材料复核](results/development_10lambda_replication/PAID_CANDIDATE_AUDIT.json)

|材料|起跳策略|160² 暖图|FH-CIE 末图|FH-VL-CIE 末图|未见发射|末频墙钟 秒|
|---|---|---|---|---|---|---|
|0003 非均匀|等权|(.996, .993, .136)|(.970, .969, .130)|(.971, .971, .137)|.882/.951|145.15/138.76|
|0003 非均匀|1λ 优先|(.420, .410, .797)|(.435, .404, .791)|(.427, .405, .790)|.881/.889|161.41/160.68|
|0004 多环|等权|(.675, .505, .235)|(.696, .532, .240)|(.696, .528, .244)|.745/.713|174.00/177.21|
|0004 多环|1λ 优先|(.573, .379, .322)|(.583, .396, .293)|(.584, .397, .288)|.915/.907|162.97/163.55|

0003 的合格 1λ 优先暖图在 10λ 开始时原目标 .61921，高于空气 .5。其两种末频各有 8 个按时审计的候选，各有 7 个达到材料门槛，其中分别有 5 和 4 个同时胜空气。两个终点因此保住几何。0004 的 1λ 暖图原高频目标 .46411 已低于空气，四条末频总计 23 个入池候选均未过材料门槛。0004 的 1λ 优先暖图材料误差较小、末频盲源误差更大。10λ 开发的成功 0002、0003 和失败 0004 给出了原目标取代空气与材料达标的不同顺序。 [0003 材料 PNG](results/development_10lambda_replication/cases/large_development_0003__10l/delayed_band/high_hop/one_first/fixed_hop_materials.png) · [PDF](results/development_10lambda_replication/cases/large_development_0003__10l/delayed_band/high_hop/one_first/fixed_hop_materials.pdf) · [0004 材料 PNG](results/development_10lambda_replication/cases/large_development_0004__10l/delayed_band/high_hop/one_first/fixed_hop_materials.png) · [PDF](results/development_10lambda_replication/cases/large_development_0004__10l/delayed_band/high_hop/one_first/fixed_hop_materials.pdf)

#### 0004 在同一 1λ 噪声门内下降 3λ

对 0004 封存的 60² 暖图，原 1λ 误差 .08962748，公开门槛 .08965231。原等权方向的四档回溯均被拒。按实际 1λ 雅可比解二次噪声根，允许步长约为原方向的 .02302 倍。这个自然缩步后，按真实原方程审计的 3λ 训练与盲源误差分别由 .64884、.64488 降到 .64093、.63685。 [约束模型和配对合同](results/development_10lambda_replication/low_discrepancy/PROTOCOL_ZH.md)

在同一盒约束 Gauss–Newton 模型里直接限制线性化 1λ 复场的噪声半径，得到较大的原 3λ 下降。最优合格试点的 1λ 误差 .08965164，3λ 训练 .51797、盲源 .51162。原细网评分 L2 .58548→.54443、内部 .37970→.36531、IoU .31646→.42653。首步实际共付 20.40 秒，缩步对照 11.30 秒，两臂各审核四个原双频试点。四个实际方向导数的切向、伴随和单边差分最大绝对差 \(2.47\times10^{-12}\)。乘子子问题停在各自 60 次内迭代上限，合格与排序均由原双频实际正演裁定。 [原端口试点](results/development_10lambda_replication/low_discrepancy/ONLINE.json) · [导数、材料和独立发射复核](results/development_10lambda_replication/low_discrepancy/VERIFIED.json)

两臂计入各自首步实际费用，继续到同一 70 秒上限。缩步臂继续接受五次，结果 L2 .58335、内部 .37869、IoU .32463，3λ 训练 .64080、独立发射 .63672。显式约束臂继续接受两次，得到 L2 .53342、内部 .37871、IoU .44820，3λ 训练 .42116、独立发射 .41178。该臂最终 1λ 原误差 .08964436。两臂实付至进程停止为 70.01、70.40 秒，均未过材料门槛。 [两条 70 秒原轨迹](results/development_10lambda_replication/low_discrepancy/continuation/SEALED_ONLINE.json) · [封存后的低频盲评](results/development_10lambda_replication/low_discrepancy/continuation/SCORES.json)

两臂继续使用相同 210 秒上限。约束臂新增七步，3λ 训练和独立发射降至 .13816、.10284，1λ 误差 .08965218 仍低于原门 .08965231。384² 材料 L2 .50419、内部 .42266、IoU .55403，外环和内环可见，细边缘及中间小体仍有误差。缩步对照在实付 135.10 秒后无合格下降，结果与 70 秒的材料和端口分数相同。约束臂实付 210.01 秒，两种暖图复核均通过原 72 发观测加 16 发留出的逐源审计。 [210 秒原时钟与退出回执](results/development_10lambda_replication/low_discrepancy/continuation_210/SEALED_ONLINE.json) · [原端口与材料分数](results/development_10lambda_replication/low_discrepancy/continuation_210/SCORES.json) · [同色标 PNG](results/development_10lambda_replication/low_discrepancy/continuation_210/low_band_materials.png) · [PDF](results/development_10lambda_replication/low_discrepancy/continuation_210/low_band_materials.pdf) · [真实墙钟轨迹 PDF](results/development_10lambda_replication/low_discrepancy/continuation_210/low_band_trajectory.pdf)

#### 210 秒暖图进入 10λ 后的材料边界

全部四条末频在同一 Mac 各给 180 秒，只用原 10λ 目标选点，统一封存后评分。两种末频方法从显式约束暖图出发，均改善材料 L2 和独立发射预测，相比各自的缩步对照也更好。约束暖图在 160² 已有 IoU .56858，末频两图略低至 .55793/.55782。四条实际付完的 25 个候选中，达到三项材料门的数量为零，最大原目标复算差 \(2.34\times10^{-15}\)。该反例支持更好的暖图能进入高频原目标更低、同时场预测更好的解，几何重叠仍有缺口。 [四条末频原结果](results/development_10lambda_replication/low_discrepancy/continuation_210/terminal_replay/SCORES.json) · [25 个候选逐一核验](results/development_10lambda_replication/low_discrepancy/continuation_210/terminal_replay/PAID_CANDIDATE_AUDIT.json) · [同色标 PNG](results/development_10lambda_replication/low_discrepancy/continuation_210/terminal_replay/discrepancy_constraint/fixed_hop_materials.png) · [PDF](results/development_10lambda_replication/low_discrepancy/continuation_210/terminal_replay/discrepancy_constraint/fixed_hop_materials.pdf)

|暖图生成|10λ 方法|全图 L2|内部 L2|背景 L2|IoU|独立发射|末频秒|
|---|---|---:|---:|---:|---:|---:|---:|
|缩步|FH-CIE|.588|.390|.440|.316|.855|173.39|
|缩步|FH-VL-CIE|.582|.397|.425|.293|.906|164.83|
|显式约束|FH-CIE|.484|.420|.241|.558|.793|164.85|
|显式约束|FH-VL-CIE|.484|.420|.241|.558|.794|163.80|

用同一 160² 真材料离线检验幅度校正能否补齐重叠。正比例缩放并裁切到 20，能改变的只有原图的超水平集合。逐个按幅值整组跨过真材料半峰阈值，并核对获胜比例的实际二值图。缩步两池的最高 IoU 都是 .60177。约束暖图两池的最高 IoU 为 .67452 和 .67464，包含所有 25 个已付候选的幅值自由度。即使离线知道真阈值，单一材料增益也无法达到 .70。后续成功需要改变原图的空间排序。 [全部候选的精确幅度上界](results/development_10lambda_replication/low_discrepancy/continuation_210/terminal_replay/SCALAR_SUPPORT_BOUND.json)

#### 10λ 多环的真实中频对照

已把两张暖图、四张旧 10λ 终点和一张同网参考统一放在 160² 上复算原 3λ 方程，每张均用原 72 发和 16 个独立发射。七批全部通过，最大逐源原残差 \(8.66\times10^{-9}\)，实付 84.19 秒。显式约束暖图的两个 10λ 终点使前向原目标各下降约 .189，但 3λ 原目标从 .01747 分别升到 .08746 和 .08567，独立 3λ 预测误差从 .1663 升到 .4546 和 .4495。正则变化不到 \(4\times10^{-7}\)。较弱暖图上的虚损臂则让两频拟合均改善。跨频冲突在前一张暖图及其两条具体更新上成立。 [同网原复场、逐源资格及分项](results/development_10lambda_middle/EXISTING_3L_AUDIT.json)

|暖图|10λ 方法|10λ 原目标变化|3λ 原目标变化|3λ 未见发射误差变化|
|---|---|---:|---:|---:|
|缩步|FH-CIE|−.09393|+.00974|+.01546|
|缩步|FH-VL-CIE|−.05090|−.00779|−.01207|
|显式约束|FH-CIE|−.18861|+.06999|+.28830|
|显式约束|FH-VL-CIE|−.18832|+.06820|+.28322|

从同一显式约束暖图出发，按两个 90 秒限额比较 10→10λ 和 6.5→10λ。每条路径的第二窗独立比较有无虚拟吸收。两个分支各实算一次首窗，子臂均计入实付首窗费用。中频 6.5λ 取原 3λ 和 10λ 的中点，用同一 384² 材料生成 72 发×96 收训练场与 16 发独立场，实付 84.45 秒，最大逐源原残差 \(1.47\times10^{-10}\)。 [固定合同](results/development_10lambda_middle/PROTOCOL_ZH.md) · [真实中频采集回执](results/development_10lambda_middle/middle_generation.json) · [观测登记](publication/catalog/OBSERVATIONS.csv)

|实际频率路径|10λ 末窗|全图 L2|内部 L2|背景 L2|IoU|10λ 原目标|10λ 未见发射|两窗墙钟，秒|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|10→10λ|无损|.4852|.4126|.2555|.4921|.4403|.9193|113.01|
|10→10λ|虚拟吸收|.4854|.4128|.2554|.4919|.4381|.9176|113.85|
|6.5→10λ|无损|.4835|.4108|.2552|.5346|.4752|.9601|105.57|
|6.5→10λ|虚拟吸收|.4837|.4110|.2552|.5337|.4734|.9581|106.24|

6.5λ 首窗实际花了 49.26 秒并逐像素返回入场暖图，暖图 IoU 为 .5686。接下来同一暖图在第二窗通过了 10λ 入场审计。与花两个窗做 10λ 的结果相比，插入中频的两个终点 IoU 高约 .042，同时 10λ 未见发射误差高约 .041。只跑一个 10λ 无损窗，与从原样暖图开始的 6.5→10λ 无损终点，材料相对差仅 .0010。中频对照的相对 IoU 收益来自少做了一次 10λ 更新，四个终点均低于暖图 IoU。开启末窗虚拟吸收只改变约 .002 的留出误差，IoU 略降。六窗实际总付 332.82 秒，18 个已审计候选位置均未达材料门，六个入选场的 16 发盲评均通过原方程检查。表内墙钟另计共用暖图和中频采集。 [原始评分、FFT、分解和迭代](results/development_10lambda_middle/SCORES.json) · [同色标 PNG](results/development_10lambda_middle/ten_lambda_middle.png) · [PDF](results/development_10lambda_middle/ten_lambda_middle.pdf)

固定两幅首段候选，在两频分别重算原训练场。6.5λ 偏好原暖图，10λ 偏好经过一次 10λ 更新的材料。由后者换回原暖图，归一化半平方数据项在 6.5λ 降 .01264，在 10λ 升 .03708。两幅材料的预测差在各自频带都远高于测量噪声尺度，两个频带都能区分这对材料。对该对象和两窗预算，中频提供了不同的拟合偏好，尚未推动新的材料几何。 [固定候选的两频原场比较](results/development_10lambda_middle/SCORES.json)

#### 10λ 多环的材料表达与粗网模型偏差

用同一 384² 真材的像素平均图，在 160² 和 192² 各做一次无损 10λ 正演。两次都用同一 72 发训练阵列和 16 发独立阵列，原方程最大逐源残差分别为 \(1.93\times10^{-9}\) 和 \(9.13\times10^{-9}\)，实付 24.33 秒和 30.40 秒。几何指标按实际粗细像素相交面积积分，训练与留出场均以原 384² 清场为比较基准。 [几何表达复核](results/development_10lambda_middle/TERMINAL_REFERENCE_RANKING.json) · [正演原回执](results/development_10lambda_middle/TERMINAL_REFERENCE.json)

|真材投影|几何 L2|内部 L2|面积 IoU|10λ 训练清场误差|10λ 带噪训练原目标|10λ 未见发射|
|---|---:|---:|---:|---:|---:|---:|
|160²|.1504|.1187|.9418|.4196|.09134|.4134|
|192²|.1154|.0943|.9591|.2710|.04050|.2700|

160² 已能表达达标的多环和中心小体，并在原带噪物理目标上达到 .09134，显著低于四条路线的 .438–.475。指定真材投影仍有相当的跨格场偏差，尽管这两格的几何误差都低。192² 把同一对象的独立发射误差由 .413 降到 .270。上述数字是一个明确材料可达到的误差，粗网模型的最优可拟合误差仍未知。 [原训练、清场与盲源比较](results/development_10lambda_middle/TERMINAL_REFERENCE.json)

固定五个 10λ 窗的已付候选，用原 384² 清场代替带噪观测后，五个窗选出的候选均相同。改用 160² 真材原场时，三次从低频暖图开始的单个高频窗改选空气，两个继续做 10λ 的窗仍选择各自末图。相对入场材料，原选点在这三个参照下均降低目标。跨网参照和测量噪声的复内积项最大绝对值分别为 .01478 和 .00062，目标差分解的最大闭合误差为 \(2.49\times10^{-15}\)。对这组候选，跨网参照偏差足以改变空气的排序，公布的噪声方向未改变入选结果。 [已付候选的固定池重排](results/development_10lambda_middle/TERMINAL_REFERENCE_RANKING.json)

#### 固定 160² 材料后的细网原正演

把显式约束暖图和两次无损 10λ 选点的每个 160² 像素原值复制到四个子像素，只更换传播网格。原 10λ 带噪端口、掩码、材料正则和独立 16 发完全相同。三次 320² 原正演与一批 384² 对照的最大逐源残差为 \(2.17\times10^{-9}\)。 [固定对照合同](results/development_10lambda_middle/NESTED_GRID_ZH.md) · [四批逐源回执](results/development_10lambda_middle/nested_grid/RESULT.json)

|固定材料|原 160² 目标|细传播 320² 目标|原 160² 未见发射|细传播 320² 未见发射|面积材料 IoU（160² 真材参考）|
|---|---:|---:|---:|---:|---:|
|约束暖图|.5122|.5163|.9971|.9990|.5686|
|首个无损 10λ 窗|.4751|.4831|.9600|.9713|.5339|
|第二个无损 10λ 窗|.4403|.4528|.9193|.9272|.4921|

空气的原目标为 .5。四个选项在两种传播网格上的次序相同，两次更新在 320² 上也降低原训练目标和留出误差。材料 IoU 同时从 .569 降至 .492。三次 320² 正演分别实付 58.94、57.69 和 57.64 秒。 [排序与费用](results/development_10lambda_middle/nested_grid/RESULT.json) · [传播网格及端口误差分解 PNG](results/development_10lambda_middle/nested_grid/nested_grid.png) · [PDF](results/development_10lambda_middle/nested_grid/nested_grid.pdf)

将 192² 像素平均真材再原样复制到 384²，可直接拆开已观测的粗格原场偏差。独立发射总相对误差为 .2700，固定材料换传播网格的差为 .2182，固定 384² 传播更换材料投影的差为 .1313。两项的平方与正交叉项 .00803 之和等于总误差平方，分别占 65.3%、23.6% 和 11.0%。训练清场的三项占比为 66.0%、22.7% 和 11.3%。该次 384² 正演实际 125.74 秒，两个网格的额外端口预计算合计 4.17 秒，160² 暖图的独立源复核另花 3.93 秒。这个多环实例的 192² 原场偏差主要落在传播离散项上。 [拆分所用原复场和内积回执](results/development_10lambda_middle/nested_grid/RESULT.json)

#### 从实际暖图沿同网参考方向移动

只在已暴露多环 0004 的离线诊断中，用实际 160² 入场暖图与面积平均真材定义直线。每个节点的材料均在原盒和支持域内。160² 核验 3λ 和 10λ，另将相同材料原样展开到 320² 核验 10λ。16 个频率与网格位置都能在原方程误差 \(10^{-8}\) 内计算，共复用四份既有场，12 次新增正演实付 355.54 秒，端口预计算 3.13 秒。表中 160² 材料分数以同一面积平均真材为参考。 [采样点与权重合同](results/development_10lambda_middle/MATERIAL_PATH_ZH.md) · [逐源原场和费用](results/development_10lambda_middle/material_path/RESULT.json) · [PNG](results/development_10lambda_middle/material_path/material_path.png) · [PDF](results/development_10lambda_middle/material_path/material_path.pdf)

|向参考移动比例|全图 L2|内部 L2|IoU|3λ 原目标 160²|10λ 原目标 160²|10λ 原目标 320²|
|---|---:|---:|---:|---:|---:|---:|
|0|.4892|.4163|.5686|.01747|.51221|.51627|
|.125|.4280|.3642|.6067|.01802|.48077|—|
|.25|.3669|.3122|.6480|.01914|.42692|.43082|
|.50|.2446|.2081|.7669|.02140|.29322|.31936|
|.75|.1223|.1041|.9017|.01835|.15030|—|
|1|0|0|1|.00658|.09134|.01945|

在已审计的节点上，两种传播网格的 10λ 原目标和未见发射误差都依次下降。半程已过原材料门，320² 的未见发射误差从 .9990 降至 .8008，终点为 .1775。3λ 原目标在前半程由 .01747 升至 .02140，未见发射误差也由 .1663 升至 .1883。对这条离线见证路径，严格 3λ 单调门会挡住这些节点，而 10λ 原观测已经支持改善材料的移动。 [原始带噪训练与清场留出](results/development_10lambda_middle/material_path/RESULT.json)

分别按原观测能量归一后，设合成目标为 \((1-w)D_3+wD_{10}+R\)。固定 \(w\) 从 .02040 到 1 时，160² 的六个相邻节点依次不增。若只要求各节点低于暖图，所需下限为 .01923。该区间来自逐段原复场差，限定在这一条已知材料方向的离线路径。 [权重区间及所有相邻差](results/development_10lambda_middle/material_path/RESULT.json)

#### 同一入场与同一步幅的方向排序

对两次已选的 10λ 无损更新，分别做一幅向参考材料移动、且与实际位移 L2 完全相同的材料。两次位移与参考方向的夹角余弦为 .156 和 .021。实际两步净损失 176、204 个真前景像素。同样长度下，参考方向净增加 148、147 个真前景像素。表中四种方向的评价共用原带噪端口和 160² 材料正则。 [四批逐源回执与材料](results/development_10lambda_middle/material_path/matched_steps/RESULT.json) · [同色标 PNG](results/development_10lambda_middle/material_path/matched_steps/matched_materials.png) · [PDF](results/development_10lambda_middle/material_path/matched_steps/matched_materials.pdf)

|入场|等长方向|材料 IoU|160² 原目标|320² 原目标|320² 未见发射|
|---|---|---:|---:|---:|---:|
|约束暖图|实际|.5339|.47513|.48312|.97131|
|约束暖图|向参考|.6063|.48174|.47110|.96134|
|首窗选点|实际|.4921|.44033|.45284|.92718|
|首窗选点|向参考|.5712|.45189|.46172|.96634|

第一次在 160² 由原目标选择的方向，到 320² 后排序翻转，参考方向的训练和留出误差都更低。第二次的排序两格一致。将 320² 与 160² 在入场点的端口差作为常量修正，第一次的实际与参考目标变为 .47226 和 .53011，仍保留原 160² 排序。两次修正在各自入场材料精确闭合，离开入场时的剩余训练端口误差为原观测范数的 .418–.602。 [固定方向和入场偏差校准](results/development_10lambda_middle/material_path/direction_weights/RESULT.json)

四个端点另做实际 3λ 原正演。第一次的实际与参考方向在 3λ 的原目标分别为 .03349、.01800，第二次为 .04968、.03364。与同一 160² 10λ 原目标合并后，\(w\in[.02040,.58104]\) 同时满足三项受检条件。直线已测节点依次不增，两次参考方向都低于各自入场，且不高于对应的实际方向。计算用了四个新增 10λ 正演合计 167.16 秒和四个新增 3λ 正演合计 47.09 秒。这个区间说明已生成的候选可以用共同原目标重新排序，其端点仍来自已知材料方向。 [所有线性不等式、原场及费用](results/development_10lambda_middle/material_path/direction_weights/RESULT.json)

#### 原观测生成的四个物理方向

从同一已付暖图出发，仅用原公开带噪复场计算候选。四臂交叉改变 10λ 传播网格和原目标。生成方向采用单 10λ 或固定权重 .75/.25 的 3λ/10λ 梯度。3λ、正则和材料自由度都在 160²。投影后的四次材料位移 L2 完全相同，为 15.981，等于旧无损首窗已付位移。每个候选在三个传播模型的原方程上都重新核验。三个实际尺度的切线和伴随内积最大差 \(3.15\times10^{-12}\)，全部原前向逐源残差小于 \(9.28\times10^{-9}\)。训练选点先封存，再读取真材和 16 个未见发射。 [对照合同](results/development_10lambda_middle/OBSERVED_GRADIENTS_ZH.md) · [封存原分、梯度和实付费用](results/development_10lambda_middle/observed_gradients/SEALED_ONLINE.json)

|方向的 10λ 传播|生成用原目标|全图 L2|内部 L2|背景 L2|材料 IoU|3λ 未见发射|10λ 320² 未见发射|
|---|---|---:|---:|---:|---:|---:|---:|
|暖图|—|.4892|.4163|.2571|.5686|.1663|.9990|
|160²|单高频|.4878|.4193|.2495|.5567|.2266|.8207|
|160²|双频|.4888|.4218|.2471|.5674|.2639|.8722|
|320²|单高频|.4837|.4076|.2607|.5745|.4146|.8439|
|320²|双频|.4858|.4128|.2563|.5811|.2420|.9024|

四臂的各自原训练目标都接受了自己的唯一试点。320² 双频候选净增加 85 个真前景像素，有最高 IoU .5811，距 .70 材料门仍有差距。按同一个 3λ/160² 和 10λ/320² 的原双频目标复排，160² 单高频候选分数最低，为 .10850，相应的 IoU 也最低，为 .5567。320² 双频候选的同一目标为 .12561。所有四步都改善了 10λ 的独立场。两条双频方向对 3λ 数据项预测下降 .03279 和 .03582，实际则上升 .01631 和 .01069，有限步余项分别为 .04910、.04651。 [盲源与材料评分](results/development_10lambda_middle/observed_gradients/SCORES.json) · [PNG](results/development_10lambda_middle/observed_gradients/observed_directions.png) · [PDF](results/development_10lambda_middle/observed_gradients/observed_directions.pdf)

三个入场波动准备分别实际使用 54.73、82.14 和 244.66 秒，且在每个频率与网格内共用一次稀疏分解给前向、伴随和切线。联合过程计入交叉正演与 I/O 实付 729.83 秒，CPU 用时 720.82 秒。该组费用是 Mac 单步机制诊断，正式 RTX 4060 的预算按 r05 单独计。 [逐源 Krylov 步数及稀疏分解](results/development_10lambda_middle/observed_gradients/SEALED_ONLINE.json)

#### 减半投影半径与固定方向半步

保持原三套梯度不变，四臂的投影半径减至 7.9905。12 次新增全波前向全部合格，最大逐源相对残差 \(5.21\times10^{-9}\)，计算、封存和 I/O 共实付 351.64 秒。320² 双频半步有本组最高 IoU .5763。320² 单高频半步的 IoU 为 .5720、共同双频原目标最低，为 .11387。它的 3λ 和 320²/10λ 未见发射误差由暖图 .1663、.9990 分别降至 .1440、.8797，是四条半步中唯一两个频带的未见发射均改善的方向。四条试点各获自身原目标接受。 [半步训练原回执](results/development_10lambda_middle/observed_gradients_half/SEALED_ONLINE.json) · [材料与未见发射](results/development_10lambda_middle/observed_gradients_half/SCORES.json) · [同色标 PDF](results/development_10lambda_middle/observed_gradients_half/observed_directions.pdf)

投影半步与原完整位移的夹角余弦在两条双频臂分别为 .9874 和 .9913。对每条完整位移沿原方向直取一半，在同一 3λ 原方程另外核验。暖图 3λ 目标为 .01747，两个直线半步分别升至 .04215、.03527，重新投影的对应半步为 .04541、.03617。即使固定方向，半步的实际数据项仍和负的一阶预测反号，双频方向上的有限步效应依然明显。两个新增 3λ 正演及准备实付 25.95 秒。 [固定方向原回执](results/development_10lambda_middle/observed_gradients_chords/SEALED_ONLINE.json) · [原目标与线性预测 PNG](results/development_10lambda_middle/observed_gradients_chords/low_band_half_steps.png) · [PDF](results/development_10lambda_middle/observed_gradients_chords/low_band_half_steps.pdf)

#### 同一 10λ 方向的 3λ 验收门

从共同双频训练目标选出的细网单高频半步出发，两臂用同一 320² 原 10λ 伴随与 160² 正则提出候选。每轮依次测试盒投影后的位移 \(7.9905,3.9952,1.9976\)。两臂沿用同一 10λ 原目标下降条件。第二臂要求 3λ 原数据项在最初暖图加一份公开复噪声期望能量的固定上限 .0214766 以内。首轮的完整步降 10λ 目标 .0571383，将 3λ 数据项推至 .0223022。验收门改选下一档半步，其 10λ 目标降 .0433637，3λ 数据项为 .0188612。此后保留臂在第二、三轮也因同一上限改选半步。两条各走三步，全部选点封存后统一评价材料和两个频率的各 16 个未见发射。 [续跑合同](results/development_10lambda_middle/OBSERVED_CONTINUATION_ZH.md) · [封存原目标与逐源回执](results/development_10lambda_middle/observed_continuation/SEALED_ONLINE.json)

|已暴露 10λ 多环 0004|10λ 训练目标|3λ 训练数据项|全图 L2|内部 L2|背景 L2|材料 IoU|3λ 未见发射|10λ 未见发射|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|共同入场|.41010|.01512|.48564|.41160|.25787|.57204|.14399|.87970|
|仅 10λ 验收|.30795|.02610|.48287|.41348|.24954|.55641|.21352|.76791|
|附加 3λ 公开上限|.30305|.02100|.48317|.41136|.25357|.56295|.18586|.75207|

3λ 门使两个频带的末端独立场误差均低于只按 10λ 验收的结果。与共同入场相比，两条末图的 10λ 独立场都改善，3λ 独立场和材料 IoU 均退化。九个续跑试点及入场材料的几何达标数为 0/10。离线最高 IoU .57577 出现在 10λ 原目标反升、未被选中的试点。该多环上，固定低频门改变了步序，仍未跨过 .70 材料门。三轮对照同时包含了门触发后缩步的作用。 [独立评分和选点复核](results/development_10lambda_middle/observed_continuation/SCORES.json) · [轨迹 PNG](results/development_10lambda_middle/observed_continuation/continuation.png) · [PDF](results/development_10lambda_middle/observed_continuation/continuation.pdf) · [同色标 PNG](results/development_10lambda_middle/observed_continuation/materials.png) · [PDF](results/development_10lambda_middle/observed_continuation/materials.pdf)

Mac 的完成批次实付墙钟 991.85 秒、CPU 978.37 秒，含 19 次原前向和 5 次原伴随。伴随复用所在材料的前向因子。计入伴随前总场重建，共 86,963 个二维 FFT 或逆 FFT 与 19 次 LU。两臂按各自消耗累计 524.07、657.39 秒，实际相同的试点与伴随只做一次。此次两臂匹配更新轮数和候选长度，正式等墙钟比较沿用 r05。原前向和伴随最大逐源相对残差分别为 \(6.31\times10^{-9}\) 和 \(9.99\times10^{-10}\)。直接以原端口差的平方范数重算两带数据项，最大差为 \(6.66\times10^{-16}\)。实际投影位移与指定值的最大差为 \(1.78\times10^{-15}\)。首跑在第一试点写回执时遇到序列化错误。修正后首试点的材料和两带复场逐元素复现，完成批次时间单独记录。 [完整回执](results/development_10lambda_middle/observed_continuation/SEALED_ONLINE.json) · [复现入口](probe_observed_ten_lambda_continuation.py)

## 完整验收分母

12 件主材料有 36 个双频采集、60 种末端网格视图。A1 有 360 条方法–视图记录，A3 四个足采样方法有 240 条，其中 60 条与 A1 共用，合计 540 条主反演。另用四个独立形状与峰值 8、10、12、16 交叉，在三个末频做 96 条末网格压力对照。A2 的五个算子臂按 60 个材料–网格视图实测。稠密内存不可运行者保留具体上界、实机可用量和停止原因。 [原始目标](ORIGINAL_REQUEST.txt) · [复算交接](CHAT_HANDOFF.md)

XINAN 的 16 个正式阶段从启动到终结回执共 21.91 小时。主组 7.72 小时、采样 9.50 小时、高对比压力 3.55 小时、算子 1.14 小时。Mac 逐组评分、独立复核和追加前向的费用在对应分支另列。 [各阶段计时回执](verification/formal_stage_timing_r05.json)

三档主数据各 12 组带噪双频复场已保存并转运至 XINAN。6λ、8λ 用 256² 细网，10λ 用 384²。36 组在线复场已核查实际端口维度、复值有限性和标称噪声。所有细网逐源原方程残差不超过 \(9.88\times10^{-9}\)，远端 36 组在线、留出与原回执均齐全。 [带噪复场目录](dataset_main_m4/online) · [逐源原正演回执](dataset_main_m4/forward)

四个压力形状、四个峰值和三档末频的 48 组双频复场已在本地齐备。6λ、8λ、10λ 的最大逐源原相对残差分别为 \(9.995,9.985,9.971\) 乘 \(10^{-9}\)。主集和压力集共 84 组均已核对原始复数阵列、六档端口索引、布尔掩码、名义噪声和逐源原残差。每档留出发射都从训练并集独立选出，验证此项时只读取公开复场与正演回执。 [84 组采集核验](verification/acquired_inputs.json) · [压力带噪复场](dataset_contrast_m4/online) · [48 组压力正演回执](dataset_contrast_m4/forward)

压力组的生成器在同一几何和同一频带的四档峰值间复用同一复噪声方向，并用各自清场范数标定幅度。封存评分按每个对象、网格和方法记录 \(8,10,12,16\) 四档结果，保留相邻测点的每次失去恢复和重新达标。原方程资格与材料门槛同时报告。每件材料在各末网格生成一幅四峰值共有色标的 \(0\le\chi\le20\) 对照，含像素平均真材、FH-CIE 和 FH-VL-CIE 的选中材料及独立发射误差。 [数据生成](large_data.py) · [封存分析入口](analyze_a.py)
