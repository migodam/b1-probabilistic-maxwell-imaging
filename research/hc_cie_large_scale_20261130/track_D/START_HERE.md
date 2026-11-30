# Track D · 连续虚拟吸收与等端口暗室布阵

D1 用一条公开可算的光滑初始剂量和同一套场流投影，重放上一轮物理路由合同。D2 在 2D 仿真、Fresnel 暗室读数和 3D 矢量仿真检验独立端口受限时的阵列设计判据。

## D1 连续统一算子

**连续剂量可以统一计算，当前共享投影方案的成像明显落后于旧路由。** 三臂覆盖 332 个历史观测 ID、260 份实测或合成观测，新跑 520 个。96 件材料的全图相对 L2，连续减旧路由的配对平均差为 +1.041，95% 区间 [0.809, 1.291]。连续减同实现零剂量为 −0.021，区间 [−0.102, 0.047]。高质量数在旧、有损、零剂量三臂分别为 36、0、0。Austria 六条件的原门为 6/6、0/6、0/6。纯剂量稍减背景误差，IoU 下降，未确认总体材料恢复收益。 [D1 中文报告](sub1_unified_operator/REPORT_D1_ZH.md) · [D1 源码和复现](sub1_unified_operator/REPRODUCE_D1_ZH.md)

## D2 等端口硬件设计

同一半弧上先按物理坐标和极化把互易端口去重，再看 Ewald 的角向缺口，最后算标定后的最弱近场材料任务。五种布阵 的二维主账中，交错相对连续的短预算全图在两算法里均改善 12/12，中位 9.9% 和 27.4%。Fresnel 五个全介质配置等权时，四个反演器的 10 秒平均双留出误差都变小。预先指定的八个频次在 30 秒仅有 2/8 个 SOM 端点受益，平均效果为 −0.577。三维 12 件材料跨两孔径配对后，全图与独立复场均改善 12/12，体 IoU 改善 9/12，闭壳封闭空腔仍未恢复。 [D2 中文报告](sub2_interleaved_hardware/REPORT_D2_ZH.md) · [三行硬件计算式](sub2_interleaved_hardware/THEORY_ZH.md)

![五种二维布阵的同端口 Ewald 对比](sub2_interleaved_hardware/synthetic/figures/ewald_and_layouts_6GHz.png)

## 复现及数据

[完整复现](REPRODUCE_ZH.md) · [公开代码与证据包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/hc-cie-track-d-20261130) · [实付成本](COST_LEDGER_ZH.md) · [配对观测登记](registry/OBSERVATIONS.csv) · [开分前复核](ASTRA_DESIGN_ZH.md) · [独立数组复算](ASTRA_FINAL_ZH.md) · [Neon 复核摘记](NEON_REVIEW_ZH.md) · [开题原请求](ORIGINAL_REQUEST.txt)
