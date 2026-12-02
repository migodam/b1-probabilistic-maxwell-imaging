# 九点开放域 Helmholtz 正演体检

用冻结材料核对相同源、接收坐标与掩码下的散射复场。原生九点 PDE 只在少数 Fresnel 名义栅格上达到严格 1% 门。无损 2.5λ 闭壳和 Austria εr=7 分别差 1.472% 和 35.123%，因此原生网格生产臂的 Gate-0 失败。首轮体检后，按空气传播系数修正源项，在已测试的共同材料上重新达到门槛。该修复属于探索臂。

## 同材料原频差异

表中的百分比是已冻结端口掩码上，PDE 与独立原 VIE 散射复场差的相对范数。两算子使用同一材料。计时取 Apple M4 的进程 CPU 秒，含算子构造、稀疏分解、逐源求解、读口及后向误差。空气修复档加计一次背景稀疏因子。原 VIE 计时和并发中的实际 wall 见逐项回执。

| 条件 | 紧域原生 | 外置环原生 | 紧域空气修复 | 空气修复最差折 | CPU 秒 紧域原生 / 直接环 / 空气修复 |
|---|---:|---:|---:|---:|---:|
| 2.5λ 无损闭壳 | 1.472% | 1.479% | .8282% | .8320% | .200 / .124 / .222 |
| 2.5λ 同壳固定 .05i 损耗 | 1.206% | — | .7085% | .7102% | .227 / — / .210 |
| Austria εr=7，400 MHz | 35.123% | 35.193% | .4279% | .4541% | .067 / .198 / .088 |
| 含弱体的合成闭壳 | 24.447% | 24.478% | .8575% | .8997% | .072 / .064 / .090 |
| Fresnel 2001 单柱，2 GHz | .8823% | .8907% | .00351% | .00418% | .185 / 1.194 / .249 |
| Fresnel 2001 双柱，2 GHz | .8267% | — | .00364% | .00395% | .186 / — / .223 |
| Fresnel 2005 Twin，8 GHz | 6.953% | 8.859% | .2726% | .4153% | .478 / 21.519 / .568 |
| Fresnel 2005 Int，8 GHz | 6.407% | — | .2927% | .3978% | .336 / — / .404 |
| Fresnel 2005 Twin，2 GHz | .6794% | .6982% | .00305% | .00307% | .287 / 4.993 / .301 |
| Fresnel 2005 Twin，4 GHz | 3.807% | — | .10959% | .11274% | .207 / — / .233 |
| Fresnel 2005 Int，2 GHz | .5561% | — | .002843% | .002887% | .217 / — / .231 |
| Fresnel 2005 Int，4 GHz | 2.927% | — | .10461% | .10966% | .205 / — / .196 |
| Fresnel 2005 Int，6 GHz | 2.619% | — | .07121% | .09549% | .370 / — / .386 |
| Fresnel 2005 Ext，8 GHz | 4.252% | — | .29046% | .41168% | .351 / — / .372 |
| Part 2 4λ 压力 | 3.917% | 3.920% | .01214% | .01269% | .797 / 5.804 / 1.042 |

2001 材料沿用 R8 名义圆柱方位诊断。2005 采用 R8 的泡沫和塑料名义截面，按样品保留内、外柱。轮内未调材料、方位或复增益。Twin 8 GHz 的名义原 VIE 对测量误差在训练折为 .415，双留出折为 1.056。跨求解器的亚百分比一致度只适用于共同模板下的离散求解；实测逐像素真值不可用。原始实测端口沿用数据档案。发布用派生数组保留 PDE 与 VIE 预测、掩码和坐标。

2.5λ 使用去卷积方脉冲 VIE 的自项、接收和符号。无损臂保持冻结观测，独立重解时材料虚部置零。固定 .05i 臂另按母档损耗重解。Austria、合成闭壳、Part 2 和 Fresnel 使用各自冻结的等面积圆盘 VIE。测量噪声和跨格差异只进入与保存观测的比对。端口汇总含各独立折、两模型各自对观测的误差，以及 PDE 差值在 VIE 复场方向的幅相成分和正交成分。

## 开放边界与误差来源

九点 Mehrstellen 算子用 −Δ−k² 号。以分片常数描述冻结像素对比度，细化只拆分同一原像素。实测入射从冻结的五项柱谐波列重建，合成场从冻结平面波列重建。外置环在扩域 PML 内六点插值。紧域等效边界同时取场值和外法向导数，以 outgoing Hankel 函数的两项 Huygens 积分传播到真实接收点。2.5λ 条件用圆形等效边界，其余主条件用四边界。

中心 Hankel 制造解经紧域读口的误差在 .0000167% 至 .0313%。对同一个外置环波场同时做口面传播与直接插值，2.5λ 壳、Austria、强闭壳分别差 .0300%、.1880%、.1076%。Twin 8 GHz 在同场上差 3.124%，显示长自由空间传播的数值色散。直接系统用 1,060,900 个节点，峰 RSS 4.24 GiB，线性相对后向误差 5.13×10⁻¹¹。独立的外置环修复在固定原生步长上，只按无材料的轴向和对角色散关系改九点真空算子的两个系数，再做同样的空气源项校准。Twin 8 GHz 的同场两读法差降至 .007194%，对原 VIE 的端口差为 .02314%，最差折 .04956%，核心 CPU 49.594 秒。这是 Twin 8 GHz 的大外置环见证，Int 6 GHz 和 Ext 8 GHz 只做紧域配对。

0.8λ PML 延长到 1.25λ 几乎不改变偏差。每原像素 1、2、3 个节点下，2.5λ 闭壳误差 1.472%、1.979%、2.394%，Austria 为 35.123%、35.010%、34.083%，Twin 8 GHz 为 6.953%、6.184%、6.112%。细化逼近连续分片材料 PDE；它不能补偿另一离散模型的电荷与自项。节点限额和 .01 对角 pivot 重试均留有原回执。pivot 改动只改变稀疏分解，数值解以单独的原矩阵后向误差验收。

空气修复只读冻结背景 Green 的平移系数及建模端口的单位背景响应。用解析圆盘自项与前两个轴向系数识别圆盘合同。圆盘族从中心及八邻位置拟合实对称九点源项，并约束轴向传播强度。去卷积方脉冲族保留五点源项，用背景自项校正近端系数。闭壳的仅远场、仅自项（含传播强度约束）、九点全拟合分别给出 1.212%、.828%、2.678%。Austria 对应 41.96%、10.27%、.428%。半径 2 的额外研究把无损闭壳压至 .392%，但扩大了源项模板。

## 复现

在本轮 Dir3 目录中，用已有 NumPy、SciPy 与 Matplotlib 环境运行。

~~~sh
PY=../../z_alg_diag_python/bin/python
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$PY" gate0_forward/run_forward.py --cases shell25 austria7 host_shell fresnel01 fresnel05 fresnel05_low part2_4lambda --modes huygens --refinements 1 2 3 --full-fold-suffix
"$PY" gate0_forward/run_forward.py --cases shell25 shell25_lossy austria7 host_shell fresnel01 fresnel01_twin fresnel05 fresnel05_int fresnel05_low part2_4lambda fresnel05_twin_4 fresnel05_int_2 fresnel05_int_4 fresnel05_int_6 fresnel05_ext_8 --modes huygens --refinements 1 --pivot .01 --full-fold-suffix
"$PY" gate0_forward/run_forward.py --cases shell25 shell25_lossy austria7 host_shell fresnel01 fresnel01_twin fresnel05 fresnel05_int fresnel05_low part2_4lambda fresnel05_twin_4 fresnel05_int_2 fresnel05_int_4 fresnel05_int_6 fresnel05_ext_8 --modes huygens --refinements 1 --pivot .01 --full-fold-suffix --air
"$PY" gate0_forward/air_test.py --cases shell25 shell25_lossy austria7 host_shell fresnel01 fresnel05 fresnel05_low part2_4lambda --conditions far self local local_free
"$PY" gate0_forward/run_forward.py --cases shell25 austria7 host_shell fresnel01 fresnel05_low part2_4lambda --modes direct --refinements 1 --pivot .01 --full-fold-suffix --max-nodes 360000
"$PY" gate0_forward/guarded_direct.py fresnel05 --nodes 1080000 --rss-gib 5.5 --seconds 165
"$PY" gate0_forward/guarded_direct.py fresnel05 --nodes 1080000 --rss-gib 5.5 --seconds 165 --air --dispersion-fit
"$PY" gate0_forward/summarize.py
~~~

[逐项简表](summary.csv) · [端口数组回算摘要](summary.json) · [正演误差和 CPU 图](forward_audit.pdf)
