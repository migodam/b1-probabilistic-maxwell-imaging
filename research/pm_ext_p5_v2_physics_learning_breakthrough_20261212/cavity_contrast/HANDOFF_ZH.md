# 闭腔公差实验复算

[主结论](REPORT_ZH.md) · [推导](THEORY_ZH.md) · [逐件数值](TABLES_ZH.md) · [合同](PLAN_ZH.md) · [观测登记](observations.csv) · [本轮文件清单](PACKAGE_FILES.csv) · [历史依赖](EXTERNAL_INPUTS.csv)

## 1　数据、代码与隔离

从 [Inv_SLAM 项目仓库](https://github.com/migodam/b1-probabilistic-maxwell-imaging) 根目录执行，所有相对路径保留。流程参照[实验手册](../../experiment_handbook/README.md)、[算子与设备](../../experiment_handbook/OPERATORS_ZH.md)及[对照勘误](../../experiment_handbook/BASELINES_AND_ERRATA_ZH.md)。本轮复用以下既有输入。

- [高 Q 观测](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209) 中的 closed_modal。3 GHz 名义器件与原波为主输入，正式六件只取 p4_k20_s75_r2_l1。H1 和 H2 另作读出。未用空腔校准测量或其他档的正演数据。
- [子体素研究](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-subcells-20261212) 中的 cavity_refine/independent，八件独立程序介质只供开发选择。原生成器为 [specimen](../cavity_refine/develop_inputs.py) 和 [fresh 规则](../cavity_refine/develop2.py)。
- [前次闭腔实验](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-overlapping-20261212) 的 seal.json 和 predictions.npz 只在全部封存后用作可选重演核验。求解中没有调用它们。

新确认组为 pm_p5_v2_closed_contrast_confirmation_20261212。按 [CLAIM_ZH.md](CLAIM_ZH.md) 和 [PLAN_ZH.md](PLAN_ZH.md) 使用种子 13847100 至 13847105 直接生成。k=i mod 4，i 从零开始，对应四种既有对比度、边缘厚度和扰动幅度。每件的几何、三态码、公差与复噪声均按预先固定的独立随机流生成。六件保留原始观测及原标签，无筛选。已完成计分后，这些对象不能再作为首次确认。计数单位为独立介质。

三组程序各有输入界限。开发只收到八件开发数据、名义物理合同和共用程序。选型锁定后采集新的确认组，封存参照取回至离线环境并从求解机删除，再向反演进程交付原组六件合法测量。任何含原组或确认组正式标签和留出测量的 NPZ 不参与反演。先封存全体材料、拟合复波、试探与两组裸阵，隔离侧再从两份 sealed.npz 中仅提取 h2_code。只有名义码传回求解机。二次装配完整波阵并写入 seal.json 后，逐件分数才可计算。全部计分与误差归因均在离线侧。预测封存后的双精度重算只需要装置、合法输入和已存预测。

## 2　从头复演

执行需 Python、NumPy、SciPy、PyTorch CPU、threadpoolctl 及 Matplotlib 和 DejaVu Sans。保留同一项目内共享算子的相对目录。使用新的副本与独立证据路径。以下单机 bash 命令按进程隔离文件。若需要同等物理隔离，把离线侧的 scored 子目录及原始输入根路径放在第二台机器，仅传回名义 H2 码。程序没有任何云服务依赖。

~~~bash
set -e
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
X="$U/cavity_contrast_replay"
Y="$J/cavity_contrast_replay"
D=.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal
test ! -e "$X"
test ! -e "$Y"
mkdir -p "$X/factor" "$Y/inputs" "$Y/scored"
cp "$U/cavity_contrast/"*.py "$X/"
cp "$U/cavity_contrast/factor/"*.py "$U/cavity_contrast/factor/FREEZE_ZH.md" "$X/factor/"
cp "$U/cavity_contrast/"{CLAIM_ZH.md,PLAN_ZH.md,FREEZE_ZH.md,LOCK.json,observations.csv,development.csv} "$X/"
export PM_CC_OUT="$Y"
export PM_CC_DEV="$J/cavity_refine/independent"
export PM_CC_HISTORY="$J/cavity_response"
export P5_CAVITY_INPUT="$Y/inputs"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cp "$D/contract.json" "$Y/inputs/"
python "$X/develop.py"
python "$X/freeze.py"
python "$X/confirm.py"
mv "$Y/confirmation/sealed.npz" "$Y/scored/confirmation.npz"
cp "$D/legal.npz" "$Y/inputs/"
python "$X/online.py"
mv "$Y/scored/confirmation.npz" "$Y/confirmation/sealed.npz"
P5_CAVITY_INPUT="$D" python "$X/nominal.py"
mv "$Y/confirmation/sealed.npz" "$Y/scored/confirmation.npz"
python "$X/forecast.py"
python "$X/double.py"
mv "$Y/scored/confirmation.npz" "$Y/confirmation/sealed.npz"
export P5_CAVITY_INPUT="$D"
for file in grade verify provenance hardware history attribution tables figures
do
    python "$X/$file.py"
done
~~~

从已存 development.csv 复核选型时可略去 develop.py。freeze.py 在已存在正式冻结单时校验参数、选型和固定日程。不同机器可有浮点末位差异，不按测试表现重选。要完全复用既有确认组测量，把 confirm.py 那行换成复制本轮证据中的 confirmation 子目录。若不需要与此前结果逐元素对照，最后一个循环可去掉 history。各次复算请使用空的新输出目录，已有封存单不会被在线程序覆盖。

[事后补充](factor/REPORT_ZH.md)不影响主结果。需复演时，在上文同一 shell 继续执行以下命令。独立反演目录只给设备、原始合法观测与主算法，先完成材料和裸阵。随后仅交付相同的已知名义码，完成 L 的预测封存。实际实验在同一 CPU 独立子目录完成该隔离。示例在单机新路径重建同样的输入目录。

~~~bash
AUX="$Y/scored/run_L"
mkdir -p "$AUX/confirmation"
cp "$Y/confirmation/legal.npz" "$AUX/confirmation/"
P5_CAVITY_INPUT="$Y/inputs" PM_CC_OUT="$AUX" python "$X/factor/run.py"
cp "$Y/nominal.npz" "$AUX/"
P5_CAVITY_INPUT="$Y/inputs" PM_CC_OUT="$AUX" python "$X/factor/forecast.py"
test -f "$AUX/factor/seal.json"
mv "$AUX/factor" "$Y/"
for file in score double check tables plot
do
    python "$X/factor/$file.py"
done
~~~

## 3　不重新求解 Maxwell 方程时的核验

本轮结果及派生证据在 [PACKAGE_FILES.csv](PACKAGE_FILES.csv) 中按仓库根目录相对路径列出。此处在新代码目录复核留出响应、全部受理判定、公差切线、形态、分解与图表，并保留原证据不变。hardware.py 会重新计算一份 hardware.npz，因此其证据先复制到新目录。图示不会重选或修改任何材料。

~~~bash
set -e
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
X="$U/cavity_contrast_review"
Y="$J/cavity_contrast_review"
test ! -e "$X"
test ! -e "$Y"
cp -R "$U/cavity_contrast" "$X"
cp -R "$J/cavity_contrast" "$Y"
export PM_CC_OUT="$Y"
export P5_CAVITY_INPUT=.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
for file in score check tables plot
do
    python "$X/factor/$file.py"
done
for file in freeze grade verify provenance hardware attribution tables figures
do
    python "$X/$file.py"
done
~~~

因子补充的 score.py 校验原始评分早于补充预测。因此先复核因子补充，再在副本中重新评分主试验，保留每次复查独立的时间戳。主试验的原始时间记录不会在副本外变化。已在仅含清单内文件与外部依赖的副本上复查表格和数值。

## 4　数组说明

[manifest.txt](manifest.txt) 每行相对本轮数值目录。源文件另列于 [PACKAGE_FILES.csv](PACKAGE_FILES.csv)。只纳入明列文件。云会话、本地私有传输目录、原始请求和外部实测均不属于该清单。归档均可用 NumPy 的 allow_pickle=False 读取。

- confirmation/legal.npz 为新组 6×20×4×4 带噪复波 y，附对象 ID、相应码表和名义反射。confirmation/sealed.npz 为原始评分参考、无噪参照、真实器件因子、新码及空场。只在裸阵封存后单独可取 h2_code，所有其他评分项均在最终预测封存后使用。
- 每件每臂 NPZ 保存共同起点 x0、m0、u0、终态 x、u、初末名义复波 y0、y、初末开路阵 open0、open_final、引导、所有试探体积及其独立上三角复波 waves、原始记录 trace_json。x0 是首个粗网阶段终点，m0 是进入细节更新前的强均值。终态 x 与 m0 逐元素相同。
- materials.npz 统一保存 12×6 个端点的两格材料和入带复波，bare.npz 保存 14×14、12×12 裸阵，nominal.npz 只有十二件的 8×8 名义新码。predictions.npz 保存同一终态两格材料、H1 的 2×4、H2 的 8×4×4 以及名义读出参数。首轴先 R 后 T，各组按对象顺序。第二轴顺序为 C0、P、N、Z、D、B。
- materials.json、bare.json 和 seal.json 记录三个阶段的时间和对象、臂序。double.npz 为双精度复算，tangent.npz 为共同点切线响应，hardware.npz 为事后实虚 400 维已实现器件误差、热噪声及各处的一阶预测。后者不进入在线求解。

- factor/ 内另有封存的 12 个事后 L 端点，沿用同样对象轴，不含重复的臂轴。12 件中每件一个 NPZ，另有合并材料、裸阵、预测、独立核验和相应日志。主试验 97 项证据、69 项源文件与补充 24 项证据、26 项源文件合计 216 项。[补充包](factor/PACKAGE_FILES.csv)是总表的子集。外部依赖 33 项另列，避免重复封装其他实验。在原项目根目录执行 `python research/pm_ext_p5_v2_physics_learning_breakthrough_20261212/cavity_contrast/manifest.py` 可重建这两份明细并核验文件、数组、时序和表格。

## 5　环境和时序

同一专属 Colab x86_64 CPU，单线程，Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、PyTorch 2.14.1+cpu。本轮未用 GPU。每臂各件单独从 .12 出发，求解期间的所有试探、网络、曲率与读出均计入该端点。各端点全额扣除一次相同冷装配，实际整批只发生一次。单件成绩以全额墙钟计，以程序内单调时钟为准，进程启动、传输、日志封装、离线制图和归档不纳入反演计时。

2026 年 12 月 12 日新加坡时间，主试验在 23 时 12 分 45 秒冻结。23 时 20 分 39 秒封存材料，23 时 21 分 25 秒封存裸阵，33 秒封存完整复波，43 秒写入计分记录。主试验实际整批拟合含装配 407.798 秒、裸阵 46.333 秒、载荷 0.053 秒。单端点冷装配为 45.000 秒，其中入带 17.146 秒、读出 27.854 秒。确认材料与观测生成另用 46.632 秒，开发与双精度重算也单列。事后 L 的[补充报告](factor/REPORT_ZH.md)另列时序与费用。全部证据取回后于 23 时 29 分 47 秒释放本次专属 CPU。
