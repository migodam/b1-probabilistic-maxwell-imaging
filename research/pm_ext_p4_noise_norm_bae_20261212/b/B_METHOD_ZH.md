# B 的器件误差传播与复算

## 物理模型

复用 Zheng Huijie 母报告及 Inv_SLAM 已曝光的 pmpc09_3d_01 至 06 合成原件。[E 的同相位合同](../../port_maxwell_full_audit_remediation_20261211/E_FROZEN_DESIGN_ZH.md)采用负时间指数。闭腔 75 dB、参考频率 3 GHz、四个主动口、八个隐藏口、每个隐藏口三档，20 个码。只拟合 3 GHz 的 20×10 个独立复数。新探头 H1 和 3.36 GHz 另一码本 H2 共用原评分器，带噪波与清洁波均除以独立留出复 RMS 标尺 0.0002。六件同物体配对。母 E 的这一组每件各有一份五标准随机噪声，不能当作六件真的共用了一次噪声实现。16 次平均把原背景噪声方向缩到 1/4，目标波不变，每件单独采集要 24 秒。与原 12 秒条件相比额外背景时长为 12 秒，若硬件确实稳定且可共用，六件分摊的增量是每件 2 秒。

母 V8 用的是每实轴热噪和独立开发件网格偏差的平方和。分别为 1.0772506×10⁻⁴ 和 1.9237764×10⁻⁴，合成标准差为 2.2048548×10⁻⁴。对固定的零均值材料及邻差先验，该标量也影响先验的相对强度。保留纯热噪 L2 分开检验。背景五标准每实轴标准差为 4.9704421×10⁻⁵。拟合始终保留原空腔阻抗差校正及 6³ 网格、[0,4] 材料盒、0.12 初值与 0.75、0.55 正则尺度。[冻结设计](FREEZE_ZH.md)和[预测定义](B_DIAGNOSTICS_ZH.md)规定主比较、消融及保留失败的方式。

## 开关与背景方向

把全部码上三角实部依次堆叠，再堆叠虚部。对第 c 码，记未加载波矩阵分块为 S，Γ 表示由八个开关组成的对角矩阵。隐藏口出射场矩阵为 B = (I − SₕₕΓ)⁻¹ Sₕₐ。互易性给出 dSₐ = Bᵀ dΓ B，继而通过原板面与上游的分式变换切线得到仪表波增量。这里不取 Hermitian 转置。原合成表征的规则是 Γ报 = Γ真 (1+a) exp(iφ)。在 Γ报 处按逆变换线性化，dΓ = −Γ报(da + i dφ)。按端口和状态聚合相同列后分别乘以 0.005/√3 和 (2π/180)/√3，得到实矩阵 G，尺寸 400×48。乘数是原生成器的均匀误差标准差。不同码只要共享触点就相关。标称值附近以原生成分布近似逆向误差，未对实际 RLC 先验作精确条件推断。

背景图表 W(Y)=A+K(Q+Y)⁻¹Kᵀ，A、Q 复对称，K 为稠密复矩阵。写 T=(Q+Y)⁻¹Kᵀ，则 dW=dA+dK·T+TᵀdKᵀ−TᵀdQ·T。用五档同一坐标的实数化 Jacobian 除以平均后背景噪声，记其薄 SVD 为 UDVᵀ。对目标输入的相同图表切线 Jη，背景因子为 E=JηVD⁻¹，尺寸 400×72。它对应局部可辨识分支的 Fisher 近似，不能涵盖错支或模型失配。

主臂冻结 C = σ²I + EEᵀ + GGᵀ，σ 为 V8 合成标准差。其 Cholesky 逆作用于残差和材料导数。15 次预算的先导只读本臂训练波，余下 30 次预算中度量固定。该算法属于可行广义最小二乘，预估权重与训练波相关。固定 C 时，最小化白化二次型等价于对线性高斯误差方向作剖面最小化，也具有相同的高斯边际似然排序。若在每步重算 C，边际似然还需 log det C 和导数。求解器没有执行这类非线性积分。

对照的 restart 只重启，diag 保留 C 的对角，eta 只保留 E，phase 只保留 G 的 24 个相位列，gamma 保留 G。joint 先由 σ²I+EEᵀ 白化，再对 48 个幅相扰动使用精确的 Γ报/(1+a) exp(−iφ)，加单位标准差归一化的二次惩罚和原误差盒，与材料一同做有界求解。这是受限 MAP，与线性化边际化有不同的目标。准确表征对照误加 G 是额外失配检验，不能用于待测臂。

## 预测与独立留出

先导处固定活跃集，用内部变量的切线 J 和材料正则算子 R 构造 K=(JᵀC⁻¹J+RᵀR)⁻¹JᵀC⁻¹。开关在仪表上的 RMS 与热噪之比为 ‖G‖F/(√400 σ热)，其一阶材料响应绝对 RMS 为 ‖KG‖F。将各件该值除以相应先导材料范数，取六件中位数 ρ，与已发布的 0.407 锚点作平方和开方，得到有意简化的条件预测 √(0.407²+ρ²)。该处理忽略活动集切换、原误差与新误差的内积、不同物体分母和中位数非线性。逐件的精确恒等式为 ‖e+δ‖²=‖e‖²+‖δ‖²+2 eᵀδ，e 为准确表征下材料误差，δ 为开关表征变化造成的估计差。封存后逐件检查交叉项。带实际开关误差的导数回代也只属于离线核对。

纯热效率在每件相同可见材料子空间中单独测。选择原始 J 奇异值大于一实轴热噪标尺的方向，两法均去掉正则、取零均值局部误差。真协方差为 σ热²I，比较 σ热²‖K‖²F 的比值，并用 512 个同噪声向量交叉检查。此时任何无偏线性左逆 K 与普通最小二乘 K₀ 的差 D 满足 DJ=0，因此 KKᵀ=K₀K₀ᵀ+DDᵀ。若对高斯白噪误加结构权重，方差不能降低。带正则的全自由变量方差另列，其偏差可变，不能沿用此结论。

## 运行

在项目根目录，可直接执行以下命令。快速核算直接读已保存连续材料、留出预测、观测及标签，不依赖原求解器。

```sh
B=research/pm_ext_p4_noise_norm_bae_20261212/b
PYTHON=python3
if [ -x Gaussian/.venv_nn/bin/python ]; then PYTHON=Gaussian/.venv_nn/bin/python; fi
"$PYTHON" "$B/b_replay.py"
sh "$B/run_b.sh"
```

推荐 Python 3.13，NumPy 2.5.3，SciPy 1.18.1，Matplotlib、threadpoolctl、scikit-rf 2.3.0。可用 PYTHON 环境变量指定带依赖的解释器。完整重放需按原相对路径展开[高 Q 闭腔包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209)、[腔体先导包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-vector-pilot-20261206)与[母 E 成像复算包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-full-audit-20261211)。母 E 包需含 closed75_phasor/fit_packets 的 paired_16、switch_error_16，及 canonical_instrument 的原合同和独立评分数组。高 Q 包提供仿真代码和 closed_modal/sealed.npz。默认复算放在 .artifacts/pm_ext_p4_noise_norm_bae_20261212/b_repro，重启时跳过已保存的端点。指定新的 PM_B_OUT 可从零开始另一次完整运行，PM_B_RESULTS 控制证据表位置。

1. [b_fit.py](b_fit.py) 仅用合法包。原母臂直接调用 bridge.fit_arm。所有方法保留 12 秒截止前最后已完整评估的最低目标值，含拒绝步费用。超时端点同臂重跑到同评估上限，保留两套结果。
2. [b_seal.py](b_seal.py) 校验端点、时间与成对输入。背景与幅相方向中心差分、Fisher 与 Cholesky 白化、训练先导的预测全部完成后封存。这里读取两包以检查除标称开关外的其余内容一致，未用差异调参。
3. [b_score.py](b_score.py) 检查整组封存才打开独立档案，计算留出波、内部和背景、体积、材料与完整网格物理复核。12³ 上将 6³ 材料逐格等值细分。连续材料相对误差不做阈值化。体积、内部和 IoU 在两网格都使用母原评分器的 0.35 阈值，母 E 的单独细网 IoU 核算使用过 0.5。
4. [b_replay.py](b_replay.py) 仅从紧凑数组独立重算，[b_figures.py](b_figures.py) 生成矢量图。成果表中 wall12 和 work45 是配对预算，不应把重复端点当成额外样本。seconds 含标定和在线求解，holdout_s 是评分时两项独立预测的额外时间。装配和整批计算、预测核验、评分分别见 [运行账](b_runtime.json)、[封存](b_seal.json)、[复核账](b_score_cost.json)。

### 重跑的最小依赖

- research/port_maxwell_full_audit_remediation_20261211 下的 e_closed75_average.py 和 evidence/e_closed75_phasor_endpoints.csv。配套 .artifacts 下同名父路径的 closed75_phasor/fit_packets/{paired_16,switch_error_16}.npz、closed75_phasor/canonical_instrument/{bridge_contract.json,bridge_sealed.npz}。
- research/port_maxwell_highq_parasitic_20261209 下的 bridge.py、geometry.py、window.py。配套 .artifacts 下同名父路径的 closed_modal/sealed.npz。
- research/port_maxwell_parasitic_ceiling_break_20261209 下的 acquire.py、design.py、evaluate.py、fit.py、forward.py、inverse.py、network.py。research/port_maxwell_hardware_bench_20261209 下的 bench.py、calibration.py、circuit_twin.py、touchstone_io.py。高 Q 原包包含这些父依赖。特定包如有路径差异，按上述相对路径恢复。
- 另需 [腔体先导代码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-vector-pilot-20261206) research/port_maxwell_vector_20261206 下的 pilot_vec_cavity.py 与 pilot_yee.py。geometry.py 在构造体积分算子时动态导入两文件。母高 Q 打包脚本只枚举了开放域先导。全依赖见[输入清单](b_inputs.csv)。
