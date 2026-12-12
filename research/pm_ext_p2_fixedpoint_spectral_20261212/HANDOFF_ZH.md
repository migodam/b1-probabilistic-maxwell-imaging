# 复算、证据与研究交接

[中文报告](REPORT_ZH.md) · [公式与证明](THEORY_ZH.md) · [本轮请求](TASK_ZH.md) · [冻结方案](DESIGN_ZH.md) · [发布包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p2-spectral-20261212) · [Colab 笔记本](https://colab.research.google.com/github/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/pm_ext_p2_fixedpoint_spectral_20261212/COLAB.ipynb)

本轮已完成四模定理与反证、28 组有限截面谱、八件合成材料的 40 次主反演与两种补充配对、两件实物的 14 次限时反演，以及历史全盒 52 个固定材料谱上界。可支持的结论为端口可见模的条件性阻尼。两件高对比均未稳定改善，实测直接 CIE-I 仍在第一阶段。未证明未知材料全局收敛，未在真实谐振闭腔上调节物理负载。

## 1　从哪里开始

项目根为 `Inv_SLAM`。原任务文件为 `research/port_maxwell_v6_blueprint_20261209/port_maxwell_report_v8.pdf`，尤其第 4.1 节。另见[实验手册](../experiment_handbook/README.md)、[Cayley 波变量研究](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/theory.html)、[母轮六体模](../port_maxwell_highres_3d_benchmark_20261211/REPORT_ZH.md)、[实测审计](../port_maxwell_full_audit_remediation_20261211/REPORT_ZH.md)。原始论文 PDF 由项目本地持有，本轮所有用到的代数式和约定已写入[证明](THEORY_ZH.md)。

从 Release 先展开 `pm-p2-spectral-20261212-replay.zip`，再把 `pm-p2-spectral-20261212-t4-supplement.zip` 的同名文件覆盖到这份新副本后，在独立目录保留解包形成的 `research/` 与隐藏的 `.artifacts/` 两棵目录。以下命令的工作目录为它们的共同父目录。解包包含母代码依赖、合成测量与预测、公开历史材料、实测派生谱、预测及计时。仓库保留代码、图和统计表。无需从公开站点取得实物测量即可查验这些派生成果。

本轮新反演计时在 Apple M4 的 CPU 上完成，细网另含 MPS。主要环境为 Python 3.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1。建议使用独立环境。若在原工作区，解释器可用 `Gaussian/.venv_nn/bin/python`。固定原论文与本轮相同的相位、积分、归一和有效掩码，不把近似内场用于最终选点。

```sh
D=research/pm_ext_p2_fixedpoint_spectral_20261212
A=.artifacts/pm_ext_p2_fixedpoint_spectral_20261212
python -m pip install -r "$D/requirements.txt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python "$D/audit.py"
python "$D/fresnel/verify.py"
python "$D/cloud_replay.py" smoke
```

上述核验只需公开的派生数据。主核验检查 1,350 个参考还原、解析亮暗模、GN 残差记录、52 个上界与双起点特征对、48 个跨网格配对。实测核验从所有已付费候选中重新选择，复算名义材料、20 组特征值数组、4 组掩码谱和 2,106 个逐源余项。若持有官方评分包，另执行 `python "$D/audit.py" --measured` 按五列物理键核验已封存的 14 组复波。[原执行结果](results/audit.json)

## 2　高负载优先在云端执行

[托管运行入口](https://colab.research.google.com/github/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/pm_ext_p2_fixedpoint_spectral_20261212/COLAB.ipynb)使用本项目公开发布包和独立输出目录。它不挂载个人云盘，不发送本机数据。选择 T4 或 L4 运行 CUDA 组，纯 CPU 实例可承担特征分解和大内存求解。每次在新目录执行单一任务。程序不会自动购买额度，运行时的实际费用依账户与实例而定。

| 模式 | 复算内容 | 主要产物 |
|---|---|---|
| `auto` | 检测 CUDA，否则选择云端 CPU 稠密谱 | 下列一种 |
| `cuda` | CuPy 双精度，3 GHz 两个高对比支撑、两种参考、16 列实际激励，CIE 6 与 DR 最多 2,048 步 | `cuda_forward.csv`，含加载残差、恢复原方程残差、相对直接电流误差 |
| `dense` | CPU 对两件高对比在 3 GHz 分别做开路与匹配全谱 | `spectra3d/` 内的完整复特征值 |
| `bounds` | CPU 逐频生成历史 24³ 全窗的 52 个 Fourier 上界并按需收紧 | `results/t4_certified.csv` |
| `endpoints` | CPU 在 4.00 与 7.25 GHz 运行双起点 Arnoldi，另保留全频粗界 | `results/t4_endpoint.csv` |
| `truth` | 用块 Arnoldi 从解析几何重做两件高对比 24³ 与 32³ 的 20 个系统 | `fresh/` 中的逐频检查点和两套观测 |
| `inverse` | 单进程重做八件五臂合成反演，预测封存后才复制评分区 | `scored/`、三组预测及新机计时 |

在已准备的远端目录也可直接运行 `python "$D/cloud_replay.py" bounds --output cloud_results` 等。CPU 使用 NumPy/SciPy，GPU 模式需环境中与 CUDA 对应的 CuPy。真值重算有较高内存与时间需求，按频率保存。云端单进程预算不能替代原共享主机上的计时。GPU 正演为附加试验，指标须与成像预算分开。

**执行状态（补充试验后更新）。** 新反演计时在本机完成。当时 Colab 隧道和公共接口分别返回 401、403。后续安装的用户级 Colab CLI 0.8.1 已恢复隧道访问。首先对 NumPy 3×3 算例做了自检，随后使用 Tesla T4 和 CuPy 14.0.1 完成两件高对比的 16 列双精度 CUDA 组。新增结果见 [T4 前向复核](CUDA_ZH.md)。首版中的历史 T4 反演与此次新增的 T4 固定材料迭代分表。笔记本已作语法检查，实际远端由 CLI 调用同一脚本，未在云端复跑所有 CPU 分支。

## 3　逐项重做或只重绘

在复算副本中执行。若使用已有工作区，保存原始表和计时，避免后续重绘、重算覆盖首轮资料。

```sh
python "$D/modal.py"
python "$D/critical.py"
python "$D/spectrum3d.py" --combine-only
python "$D/paired_mesh.py"
python "$D/figures.py"
python "$D/compare.py"
python "$D/cuda_compare.py"
python "$D/fresnel/figures.py"
python "$D/render.py"
```

- [modal.py](modal.py)与[critical.py](critical.py)输出谱半径、奇异值、直接物理码恢复、内层停止、混合极点和单参数 GN。`inverse_trace.csv` 的 `direct_res` 是实际直接原解残差。未做固定点还原的步，其 `original_res` 留空。联合探测的 `first_port=-1` 也可能由体源率先触发增长门，需看 `drive_trace.csv`。
- [spectrum3d.py](spectrum3d.py)复用母核的离散模板。`--combine-only` 仅汇总。完整复算可在云端副本中把 `results/spectra3d` 改名留档，再无参数运行该脚本。已有逐项 CSV 是续跑跳过标记。主频全谱存 NPZ，其他三频的 `Arnoldi2` 存两次主 Ritz 值。残差或两次估计不合时回退稠密谱。[compare.py](compare.py)从复数数组重新提取半径并检查 DR 谱映射。
- [paired_mesh.py](paired_mesh.py)读取已封存预测，按分片常数与最小公倍数网格计算真实体积和误差，生成 [240 行](results/paired_mesh.csv)及[48 个差值](results/paired_mesh_change.csv)。只读 32³ 评分使用独立参考，既有拟合保持固定。
- [t4_endpoint.py](t4_endpoint.py)和[verify_bound.py](verify_bound.py)分别产生 `t4_endpoint.csv`、`t4_bound.csv`、`t4_certified.csv`。公开输入在 `results/t4/`。原始第 5 步材料、末步拒绝与各步耗时分开保存。同一频点多行共享准备和估计时间，汇总时每频只计一次。若先前已完成初步包络，`verify_bound.py --resume` 只对未通过项加密。
- [细网与设备记录](acquisition/README.md)、[合成五臂命令](synthetic/REPRODUCE_ZH.md)、[实测七臂命令](fresnel/REPRODUCE_ZH.md)给出各自参数、数据路径、计时与重新拟合步骤。合成及实测三切面、体积图、训练曲线和同时间前缀由各自图表脚本生成。主脚本 `render.py` 将研究正文连成静态页面，公式用 MathJax。

## 4　数据来源和封存边界

| 内容 | 编号和文件位置 | 可见性 |
|---|---|---|
| 模态模型 | `pm_p2_modal_20261212`，[定义](modal.py)、[扫描](results/modal_spectrum.csv) | 本轮生成的算子检验，无独立实物 |
| 三维合成 | `pm_p2_3d_20261212`，[48 个完整编号和母轮映射](acquisition/observations.csv) | 原六件有评分史，新两件复用对应几何种子。24³ 训练仅读 `acquisition/legal`，评分读 `vault` 及 `ref32/vault` |
| 公开预测 | `synthetic/runs`、`predictions`、`replay`、`cpu5`、`step4` 与三份封存清单 | 分别保留墙钟、进程时间与同一步数，未混作独立材料 |
| 真实观测 | `fresnel3d_TwoCubes_iop_processed` 与 `fresnel3d_CubeSpheres_iop_processed` | [原作者资料](https://doi.org/10.1088/0266-5611/25/2/024001)，训练包与官方实测复波未再分发。历史物体与成绩已公开，研究者在清点时见过一行 5.25 GHz PP |
| 实测派生结果 | `fresnel/evidence` 及归档 `fresnel/target-01`、`target-03` | 新臂含封存材料、合成预测、物理键、计时与审计记录。原波评分需要原 IOP 包 |

复用资料的入口已经写入实验手册的两组数据登记、63 行观测记录、5 项算子及基线勘误。选取观测时仍以完整 ID 和观测角色为准。原始物体、真实波、带噪复数预测、源程序、封存文件与费用记录各有不同用途。临时稠密矩阵、检查预览和编译缓存可由脚本重建。

## 5　哪些新证据可能改变判断

最有判别力的后续实验是在可调谐腔体中测量加载前后的复频极点和恢复误差，同时为近暗模增加独立内部探测。在算法上，优先检测受限算子 $(G_v-G)P_r$ 和原物理复核费用。若可行空间余项已经接近零，继续仅优化全空间 $\rho$ 的收益难以进入材料更新。即使得到更快的有限步求解，还须在同设备、同先验、同表示、同预算下通过原物理及未见复波。
