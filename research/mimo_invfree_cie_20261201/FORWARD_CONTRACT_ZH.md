# 细网正演、直接读数和留出接收

本轮检验在所有局域加载端口均可驱动、可读取的条件下，能否用原始带噪端口功率波和未知外层消元重建连续高对比介质。旧 MIMO 包是小维度有限模型。既有 SRAP 保存的是远场平面波或线源复场，无法从这些历史观测取得带对角元的完整局域响应矩阵。新观测沿用登记材料，采用本轮独立的外层和接收模型。

## 物理与离散

- 使用二维标量 TM、时间因子 $e^{-i\omega t}$、$c=3\times10^8$ m/s、$f=400$ MHz。成像区域为边长 2 m 的居中方域，细网 96²、逆网 32²。网格数组按 $y,x$ 排列，扁平化时 $x$ 最快。介电对比度 $\chi=\varepsilon_r-1$ 为实非负值。
- 外层为全部可寻址的局部点加载。母阵元 $j$ 位于半径 1.48 m 的 $\theta_j=2\pi(j+0.5)/48$，取 $j=0,3,\ldots,45$ 或 $0,2,\ldots,46$ 组成 16、24 阵元。训练包含完整 $r\times r$ 复矩阵。格林函数 $g(R)=iH_0^{(1)}(kR)/4$，外层自项取 $i/4$，点模型的实自项已吸收到局部失谐变量 $d$。
- 细网独立实现正方形脉冲 Galerkin 积分。内部 Green 块为对测试、源两侧格点方形面积的归一化双平均。近邻用高阶张量积分，自项用包含三角形变换的奇异积分。外部点和内部方形之间用单边面积平均。积分电流为 $q_i=k^2h^2\chi_i E_i$，其中 $E_i$ 为测试单元平均场。内部传播以精确零填充块 Toeplitz 卷积计算，在 96² 格点上保留全部多次散射，GMRES 每右端独立检查原状态方程残差。
- 两阵列共用同一材料及同一组主母阵元入射列。方形细网响应采用 Schur 消元生成。令 $T_i=(I-X_iG_{ii})^{-1}X_i$，$X_i=\operatorname{diag}(k^2h^2\chi)$，$A=G_{oi}T_iG_{io}$，则 $K=[\operatorname{diag}(d)-G_{oo}-A]^{-1}$。反演使用另写的 32² 算子，训练公开文件只保存精确外层点块 $G_{oo}$。

## 功率、漂移与噪声

令已知馈线常数 $\Gamma=.035$，测量耦合 $C=\sqrt{2\Gamma}I$。$d_j=\xi_j-i(\Gamma+\gamma_j)$，$\xi_j\sim U[-.20,.22]$，$\gamma_j\sim U[.01,.045]$。公开的标称值为 $\xi=0,\gamma=.025$。同一对象的两尺寸阵列在共有阵元采用相同漂移。同一实部范围跨越被动 $d$ 的两个下半平面象限。局部负虚部保留馈线耗散及吸收。$S=I+i C K C$ 为功率波响应。在有限模型中 $\operatorname{Im}G\succeq0$ 源于自由空间远场角平均，负虚部 $M$ 至少含 $\Gamma I$，给出 $S^*S\preceq I$。

每个源依次以 $a=1/\sqrt r$ 激励，整套 $r$ 次激励的功率波入射平方和为 1。干净读数 $b=a S$。标准噪声 $Z=(N_1+iN_2)/\sqrt2$，两个实标准高斯矩阵独立。采用 $\eta\in\{.01,.03,.05,.10\}$，观测为 $b_{obs}=b+(\eta/r)Z$。噪声基准为固定发射参考 $\|aI\|_F=1$，不依赖内部材料或外层漂移。训练矩阵直接保留噪声，不使用互易平均或按抽样后的范数缩放。同一材料、阵列、漂移组合复用同一个 $Z$ 做四种噪声幅度，同一观测文件用于所有反演臂。原始波到局域响应的已知变换是 $K_{obs}=C^{-1}(b_{obs}/a-I)C^{-1}/i$。收据另列实际噪声幅度相对总波、去除直接项的响应波和同漂移空域扣除后的材料增量。

随机种子为 NumPy `SeedSequence` 列表。漂移用 `[2026120101, material_index]` 分别抽完整 48 阵元的失谐、损耗。训练用 `[2026120102, material_index, r, stress_flag]`，留出用独立的 `[2026120103, material_index, r, stress_flag]`。闭壳额外压力组将吸收设为零，只在空域模型上扫描 841 个均匀失谐点，取 $\sigma_{min}(\operatorname{diag}(d)-G_{oo})$ 最小者，再将该外层用于同一份闭壳。只有空域最小奇异值不超过常规随机空域中位数 0.65 倍，才在对应阵列称作近谐振压力组。

## 接收留出

8 个非加载理想探针位于半径 1.68 m 和角度 $2\pi(p+0.375)/8$，$p=0,\ldots,7$。这些位置与所有训练端口不同，用同一套入射功率激励，接收通道始终不参与拟合。探针输出为有固定标量标定的场采样 $b_h=i\sqrt{2\Gamma}a(G_{ho}+G_{hi}T_iG_{io})KC$，这里右侧 $C$ 对应激励侧。在相同读出单位加独立的 $\eta/r$ 复噪声。主预测由各方法自己的 $\hat\chi,\hat d$ 重新计算，并与已保存总波比较。离线可将预测中同一估计漂移的空域基线扣掉，与真正同漂移空域扣除后的干净参考比较，以量化内部材料增量的可预测性。

## 材料与暴露史

12 件 SRAP 固定取原研究确认集连续 ID `s2d_005`–`s2d_016`，覆盖六个生成族。原始几何由项目 SRAP 编写的连续坐标材料生成器、原种子和族置换重建，在新网格上保留源模型。旧算法已见这些材料的历史仿真输出，本轮新外层、噪声和探针从未参与旧研究。另保留 `s2d_001` 作为本轮独立开发对象，从确认集排除。四件公开范例取 R8／killtest 已登记几何，分别为 Austria 的 `austria_eps4_400MHz`、`austria_eps5p5_400MHz`，以及 `new_double_rings` 和带内部核的 `new_eccentric_shell`。两个 Austria 范例共享轮廓样式。额外压力组沿用闭壳原材料。四件范例和压力组均不作为 12 件 SRAP 主统计的新增独立样本。

材料生成所依赖的历史源码和登记位置如下。

- SRAP 原始材料 `research/srap_cie_array_study_20261121/data2d.py`，折线几何 `research/limited_aperture_routed_dr_20261120/run_la_study.py`。历史 `data/truth/{object_id}__pw180_10x20.npz` 保存 32² 参考。用细网的 3×3 面积均值比对其 $m$，逐对象登记误差和原输入 SHA256。
- Austria 函数 `research/delegated/max_struct_r1/r8_worktree/research/research_max_struct_r8/src/paper_physics.py`。
- 双环和闭壳函数及位姿种子 `research/top_venue_killtest_20261120/run_killtest.py`，原始对象索引 6 和 7。

## 数据接口

观测 ID 形如 `mimo_s2d_005__r16__n01__random`。压力组后缀为 `empty_tuned`。所有 NPZ 可用 NumPy 无 pickle 模式读取。

| 相对输出目录 | 消费者与数组 |
|---|---|
| `public/observations.json`、`public/{id}.npz` | 普通反演。含 ID、频率、波数、逆网格边长和格点数、端口位置和母阵元物理编号、`Goo`、`d_nominal`、`K_obs`、`raw_obs`、`rx_coupling`、`incident_amplitude`、`raw_sigma`、`noise_fraction` |
| `oracle/{id}.npz` | 仅 Oracle 可读，含 ID 和 `d_true` |
| `truth/{object_id}.npz` | 仅离线评分／复核，含 `chi_fine[96,96]`、`chi_coarse[32,32]`、原材料编号和族、细网电流及状态残差 |
| `heldout/{id}.npz` | 仅离线评分／复核，含 8 个留出位置、标定、点传播 `Gho`、$8\times r$ 的 `raw_probe_clean`、`raw_probe_obs`、`raw_probe_empty`、`raw_probe_noise` |
| `audit/{id}.npz`、`audit/fine_geometry.npz` | 仅离线复核，含完整的干净、空域、噪声和状态数组以及核与耦合；压力扫描另存 |
| `audit/generation_receipt.json` | 仅离线复核，逐材料算子成本及状态残差，逐观测数据校验值、物理量、噪声分母、互耦与整套压力组资格 |

在 Inv_SLAM 根目录运行，`--output` 指向新路径。生成代码可在主仓库以外运行，若没有历史 SRAP 标签，将在收据中注明未执行档案对照。

```sh
PYTHONDONTWRITEBYTECODE=1 Gaussian/.venv_nn/bin/python \
  research/mimo_invfree_cie_20261201/generate.py --cohort development \
  --output research/mimo_invfree_cie_20261201/rebuild_dev
PYTHONDONTWRITEBYTECODE=1 Gaussian/.venv_nn/bin/python \
  research/mimo_invfree_cie_20261201/generate.py --cohort confirmation \
  --output research/mimo_invfree_cie_20261201/rebuild_data
```
