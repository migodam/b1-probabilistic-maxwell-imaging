# 失效机制与观察到的边界

同一真材的新负载 RF 误差先在每件内跨频取中位，再按独立材料汇总。每格为 RMS/σ，括号为低于一倍共同接收噪底的材料数。数值参照为 40 ms 复噪声。

| RF 方法 | 物理场景 | 温和 R1 | 强耦合共享 R2 | 目标期跳变 R3 |
|---|---|---:|---:|---:|
| Known RF network, equal VNA time | TE | 0.162 (6/6) | 0.162 (6/6) | 0.136 (6/6) |
| Known RF network, equal VNA time | 3D | 0.171 (6/6) | 0.17 (6/6) | 0.144 (6/6) |
| Known RF network, equal VNA time | TM · 350 MHz | 0.246 (9/9) | 0.243 (9/9) | 0.215 (9/9) |
| Stale offline SOLT | TE | 0.162 (6/6) | 30.7 (0/6) | 348 (0/6) |
| Stale offline SOLT | 3D | 0.173 (6/6) | 35.8 (0/6) | 270 (0/6) |
| Stale offline SOLT | TM · 350 MHz | 0.248 (9/9) | 59.6 (0/9) | 133 (0/9) |
| Per-port refresh | TE | 0.418 (6/6) | 13.8 (0/6) | 97.1 (0/6) |
| Per-port refresh | 3D | 0.441 (6/6) | 13.2 (0/6) | 91.9 (0/6) |
| Per-port refresh | TM · 350 MHz | 0.631 (9/9) | 25.4 (0/9) | 34.6 (0/9) |
| Seven-state shared-map plug-in | TE | 0.535 (6/6) | 0.539 (6/6) | 343 (0/6) |
| Seven-state shared-map plug-in | 3D | 0.595 (6/6) | 0.602 (6/6) | 275 (0/6) |
| Seven-state shared-map plug-in | TM · 350 MHz | 1.27 (1/9) | 1.3 (1/9) | 121 (0/9) |
| Native 5+1 fixed GLS | TE | 0.494 (6/6) | 0.498 (6/6) | 343 (0/6) |
| Native 5+1 fixed GLS | 3D | 0.549 (6/6) | 0.555 (6/6) | 275 (0/6) |
| Native 5+1 fixed GLS | TM · 350 MHz | 1.17 (2/9) | 1.2 (1/9) | 121 (0/9) |
| Resistive 4+1, 0.5% load tolerance | TE | 14.7 (0/6) | 13.6 (0/6) | 115 (0/6) |
| Resistive 4+1, 0.5% load tolerance | 3D | 12.4 (0/6) | 12.5 (0/6) | 122 (0/6) |
| Resistive 4+1, 0.5% load tolerance | TM · 350 MHz | 11.7 (0/9) | 17.2 (0/9) | 231 (0/9) |
| Resistive 4+1, 1% load tolerance | TE | 16.4 (0/6) | 15.4 (0/6) | 114 (0/6) |
| Resistive 4+1, 1% load tolerance | 3D | 14.4 (0/6) | 15.3 (0/6) | 122 (0/6) |
| Resistive 4+1, 1% load tolerance | TM · 350 MHz | 12.4 (0/9) | 18.3 (0/9) | 231 (0/9) |
| Upstream series | TE | 0.651 (6/6) | 0.654 (6/6) | 148 (0/6) |
| Upstream series | 3D | 0.681 (6/6) | 0.686 (6/6) | 50.9 (0/6) |
| Upstream series | TM · 350 MHz | 8.75 (0/9) | 8.77 (0/9) | 52.5 (0/9) |
| Upstream series with fitted shunt | TE | 0.613 (6/6) | 0.612 (6/6) | 35.5 (0/6) |
| Upstream series with fitted shunt | 3D | 0.646 (6/6) | 0.641 (6/6) | 12.6 (0/6) |
| Upstream series with fitted shunt | TM · 350 MHz | 8.26 (0/9) | 8.18 (0/9) | 15.7 (0/9) |
| Deep series, no compensation | TE | 0.447 (6/6) | 0.446 (6/6) | 0.443 (6/6) |
| Deep series, no compensation | 3D | 0.664 (6/6) | 0.668 (6/6) | 0.652 (6/6) |
| Deep series, no compensation | TM · 350 MHz | 8.46 (0/9) | 8.48 (0/9) | 7.99 (0/9) |
| Deep series, fixed protection | TE | 0.447 (6/6) | 0.446 (6/6) | 0.443 (6/6) |
| Deep series, fixed protection | 3D | 0.664 (6/6) | 0.668 (6/6) | 0.652 (6/6) |
| Deep series, fixed protection | TM · 350 MHz | 8.46 (0/9) | 8.48 (0/9) | 7.99 (0/9) |
| Deep series, two-step compensation | TE | 0.479 (6/6) | 0.477 (6/6) | 0.474 (6/6) |
| Deep series, two-step compensation | 3D | 0.71 (6/6) | 0.714 (6/6) | 0.697 (6/6) |
| Deep series, two-step compensation | TM · 350 MHz | 9.05 (0/9) | 9.08 (0/9) | 8.55 (0/9) |

对应的材料与独立波比较按以下口径读取。数值为相对同场景对照算出的逐母体差，正数表示该方法误差较大。两侧都通过留出网格收敛检查才比较波。置信区间按物体重采样，独立样本量较小。

| 场景 | 对照 | 被比较的方法 | 量 | 较好/配对件数 | 中位差及 95% 区间 |
|---|---|---|---|---:|---:|
| TE R1 | native five fixed GLS | Stale offline SOLT | 材料 Rel-L2 | 5/6 | -0.0295 [-0.073, +0.0243] |
| TE R1 | native five fixed GLS | Stale offline SOLT | H2 / σ | 5/6 | -0.0283 [-0.0634, -0.00526] |
| TE R1 | native five fixed GLS | Per-port refresh | 材料 Rel-L2 | 0/6 | +0.0346 [+0.017, +0.0642] |
| TE R1 | native five fixed GLS | Per-port refresh | H2 / σ | 1/6 | +0.0247 [-0.00636, +0.0769] |
| TE R1 | native five fixed GLS | Seven-state shared-map plug-in | 材料 Rel-L2 | 1/6 | +0.0104 [-0.00325, +0.0178] |
| TE R1 | native five fixed GLS | Seven-state shared-map plug-in | H2 / σ | 0/6 | +0.00696 [+0.00165, +0.0119] |
| TE R1 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | 材料 Rel-L2 | 0/6 | +0.229 [+0.141, +0.424] |
| TE R1 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | H2 / σ | 0/6 | +0.475 [+0.392, +0.814] |
| TE R1 | native five fixed GLS | Resistive 4+1, 1% load tolerance | 材料 Rel-L2 | 0/6 | +0.217 [+0.181, +0.404] |
| TE R1 | native five fixed GLS | Resistive 4+1, 1% load tolerance | H2 / σ | 0/6 | +0.768 [+0.236, +1.17] |
| TE R1 | native five fixed GLS | Upstream series | 材料 Rel-L2 | 2/6 | +0.0348 [-0.0187, +0.0684] |
| TE R1 | native five fixed GLS | Upstream series | H2 / σ | 2/6 | +0.0208 [-0.0381, +0.0828] |
| TE R1 | native five fixed GLS | Upstream series with fitted shunt | 材料 Rel-L2 | 1/6 | +0.0557 [+0.00231, +0.0825] |
| TE R1 | native five fixed GLS | Upstream series with fitted shunt | H2 / σ | 2/6 | +0.0383 [-0.0407, +0.104] |
| TE R1 | native five fixed GLS | Deep series, no compensation | 材料 Rel-L2 | 1/6 | +0.035 [-0.0871, +0.0998] |
| TE R1 | native five fixed GLS | Deep series, no compensation | H2 / σ | 2/6 | +0.0245 [-0.0666, +0.0641] |
| TE R1 | native five fixed GLS | Deep series, fixed protection | 材料 Rel-L2 | 1/6 | +0.0488 [-0.117, +0.181] |
| TE R1 | native five fixed GLS | Deep series, fixed protection | H2 / σ | 2/6 | +0.0527 [-0.0653, +0.085] |
| TE R1 | native five fixed GLS | Deep series, two-step compensation | 材料 Rel-L2 | 1/6 | +0.0418 [-0.103, +0.11] |
| TE R1 | native five fixed GLS | Deep series, two-step compensation | H2 / σ | 2/6 | +0.0659 [-0.0441, +0.124] |
| TE R1 | native five fixed GLS | Immediate joint RF fit | 材料 Rel-L2 | 3/6 | -0.0225 [-0.0933, +0.0184] |
| TE R1 | native five fixed GLS | Immediate joint RF fit | H2 / σ | 4/6 | -0.01 [-0.0166, +0.0124] |
| TE R1 | native five fixed GLS | Fisher-constrained RF fit | 材料 Rel-L2 | 4/6 | -0.0289 [-0.0803, +0.0403] |
| TE R1 | native five fixed GLS | Fisher-constrained RF fit | H2 / σ | 5/6 | -0.0125 [-0.0239, +0.00274] |
| TE R2 | native five fixed GLS | Stale offline SOLT | 材料 Rel-L2 | 0/6 | +0.238 [+0.136, +0.31] |
| TE R2 | native five fixed GLS | Stale offline SOLT | H2 / σ | 1/6 | +0.17 [+0.0323, +0.329] |
| TE R2 | native five fixed GLS | Per-port refresh | 材料 Rel-L2 | 0/6 | +0.254 [+0.175, +0.382] |
| TE R2 | native five fixed GLS | Per-port refresh | H2 / σ | 0/6 | +0.174 [+0.0847, +0.353] |
| TE R2 | native five fixed GLS | Seven-state shared-map plug-in | 材料 Rel-L2 | 2/6 | +0.012 [-0.00432, +0.022] |
| TE R2 | native five fixed GLS | Seven-state shared-map plug-in | H2 / σ | 0/6 | +0.00309 [+0.00171, +0.0134] |
| TE R2 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | 材料 Rel-L2 | 0/6 | +0.233 [+0.162, +0.42] |
| TE R2 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | H2 / σ | 0/6 | +0.476 [+0.429, +0.91] |
| TE R2 | native five fixed GLS | Resistive 4+1, 1% load tolerance | 材料 Rel-L2 | 0/6 | +0.291 [+0.216, +0.577] |
| TE R2 | native five fixed GLS | Resistive 4+1, 1% load tolerance | H2 / σ | 0/6 | +0.822 [+0.537, +1.31] |
| TE R2 | native five fixed GLS | Upstream series | 材料 Rel-L2 | 1/6 | +0.0377 [-0.00727, +0.0789] |
| TE R2 | native five fixed GLS | Upstream series | H2 / σ | 1/6 | +0.0369 [-0.00617, +0.105] |
| TE R2 | native five fixed GLS | Upstream series with fitted shunt | 材料 Rel-L2 | 0/6 | +0.0411 [+0.0181, +0.0879] |
| TE R2 | native five fixed GLS | Upstream series with fitted shunt | H2 / σ | 1/6 | +0.0484 [-0.0157, +0.133] |
| TE R2 | native five fixed GLS | Deep series, no compensation | 材料 Rel-L2 | 1/6 | +0.0337 [-0.0937, +0.0783] |
| TE R2 | native five fixed GLS | Deep series, no compensation | H2 / σ | 1/6 | +0.0443 [-0.0584, +0.0652] |
| TE R2 | native five fixed GLS | Deep series, fixed protection | 材料 Rel-L2 | 1/6 | +0.0525 [-0.0962, +0.105] |
| TE R2 | native five fixed GLS | Deep series, fixed protection | H2 / σ | 1/6 | +0.0638 [-0.0402, +0.0779] |
| TE R2 | native five fixed GLS | Deep series, two-step compensation | 材料 Rel-L2 | 1/6 | +0.0341 [-0.0625, +0.0819] |
| TE R2 | native five fixed GLS | Deep series, two-step compensation | H2 / σ | 1/6 | +0.0805 [-0.00772, +0.115] |
| TE R2 | native five fixed GLS | Immediate joint RF fit | 材料 Rel-L2 | 3/6 | -0.0232 [-0.0877, +0.0227] |
| TE R2 | native five fixed GLS | Immediate joint RF fit | H2 / σ | 4/6 | -0.00814 [-0.019, +0.0139] |
| TE R2 | native five fixed GLS | Fisher-constrained RF fit | 材料 Rel-L2 | 3/6 | -0.0122 [-0.0769, +0.0371] |
| TE R2 | native five fixed GLS | Fisher-constrained RF fit | H2 / σ | 4/6 | -0.00513 [-0.0164, +0.0108] |
| TE R3 | native five fixed GLS | Stale offline SOLT | 材料 Rel-L2 | 4/6 | -0.0287 [-0.229, +0.0144] |
| TE R3 | native five fixed GLS | Stale offline SOLT | H2 / σ | 5/6 | -0.211 [-2.2, +0.0603] |
| TE R3 | native five fixed GLS | Per-port refresh | 材料 Rel-L2 | 4/6 | -0.164 [-0.966, +0.527] |
| TE R3 | native five fixed GLS | Per-port refresh | H2 / σ | 6/6 | -4.93 [-13.5, -0.139] |
| TE R3 | native five fixed GLS | Seven-state shared-map plug-in | 材料 Rel-L2 | 3/6 | -5.11e-05 [-0.0143, +0.0126] |
| TE R3 | native five fixed GLS | Seven-state shared-map plug-in | H2 / σ | 1/6 | +0.00438 [-0.00014, +0.361] |
| TE R3 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | 材料 Rel-L2 | 0/6 | +0.838 [+0.339, +1.59] |
| TE R3 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | H2 / σ | 3/6 | +3.35 [-6.05, +13.6] |
| TE R3 | native five fixed GLS | Resistive 4+1, 1% load tolerance | 材料 Rel-L2 | 1/6 | +0.74 [-0.38, +1.44] |
| TE R3 | native five fixed GLS | Resistive 4+1, 1% load tolerance | H2 / σ | 4/6 | -3.13 [-12, +8.88] |
| TE R3 | native five fixed GLS | Upstream series | 材料 Rel-L2 | 6/6 | -0.946 [-1, -0.167] |
| TE R3 | native five fixed GLS | Upstream series | H2 / σ | 6/6 | -9.8 [-20.4, -0.138] |
| TE R3 | native five fixed GLS | Upstream series with fitted shunt | 材料 Rel-L2 | 1/6 | +0.205 [-0.0601, +0.698] |
| TE R3 | native five fixed GLS | Upstream series with fitted shunt | H2 / σ | 3/6 | -3.88 [-11.7, +7.42] |
| TE R3 | native five fixed GLS | Deep series, no compensation | 材料 Rel-L2 | 6/6 | -1.23 [-1.53, -0.605] |
| TE R3 | native five fixed GLS | Deep series, no compensation | H2 / σ | 6/6 | -14.2 [-23.6, -5.1] |
| TE R3 | native five fixed GLS | Deep series, fixed protection | 材料 Rel-L2 | 6/6 | -1.23 [-1.47, -0.606] |
| TE R3 | native five fixed GLS | Deep series, fixed protection | H2 / σ | 6/6 | -14.2 [-23.5, -5.1] |
| TE R3 | native five fixed GLS | Deep series, two-step compensation | 材料 Rel-L2 | 6/6 | -1.1 [-1.53, -0.638] |
| TE R3 | native five fixed GLS | Deep series, two-step compensation | H2 / σ | 6/6 | -14.1 [-23.5, -5.08] |
| TE R3 | native five fixed GLS | Immediate joint RF fit | 材料 Rel-L2 | 0/6 | +0.608 [+0.437, +0.951] |
| TE R3 | native five fixed GLS | Immediate joint RF fit | H2 / σ | 2/6 | +4.77 [-4.94, +12.7] |
| TE R3 | native five fixed GLS | Fisher-constrained RF fit | 材料 Rel-L2 | 1/6 | +0.021 [-0.0587, +0.128] |
| TE R3 | native five fixed GLS | Fisher-constrained RF fit | H2 / σ | 2/6 | +0.168 [-0.172, +8.97] |
| 3D R1 | native five fixed GLS | Stale offline SOLT | 材料 Rel-L2 | 2/6 | +0.00408 [-0.00459, +0.0143] |
| 3D R1 | native five fixed GLS | Stale offline SOLT | H2 / σ | 2/6 | +0.0222 [-0.0505, +0.0611] |
| 3D R1 | native five fixed GLS | Per-port refresh | 材料 Rel-L2 | 3/6 | +2.96e-05 [-0.0106, +0.00918] |
| 3D R1 | native five fixed GLS | Per-port refresh | H2 / σ | 2/6 | +0.0228 [-0.0659, +0.0419] |
| 3D R1 | native five fixed GLS | Seven-state shared-map plug-in | 材料 Rel-L2 | 3/6 | +0.000156 [-0.0188, +0.0133] |
| 3D R1 | native five fixed GLS | Seven-state shared-map plug-in | H2 / σ | 3/6 | +0.00859 [-0.103, +0.0708] |
| 3D R1 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | 材料 Rel-L2 | 0/6 | +0.0316 [+0.0167, +0.292] |
| 3D R1 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | H2 / σ | 0/6 | +1.47 [+0.946, +4.93] |
| 3D R1 | native five fixed GLS | Resistive 4+1, 1% load tolerance | 材料 Rel-L2 | 0/6 | +0.0871 [+0.0508, +0.122] |
| 3D R1 | native five fixed GLS | Resistive 4+1, 1% load tolerance | H2 / σ | 0/6 | +2.1 [+1.38, +2.55] |
| 3D R1 | native five fixed GLS | Upstream series | 材料 Rel-L2 | 0/6 | +0.0256 [+0.00774, +0.0444] |
| 3D R1 | native five fixed GLS | Upstream series | H2 / σ | 0/6 | +0.284 [+0.159, +0.4] |
| 3D R1 | native five fixed GLS | Upstream series with fitted shunt | 材料 Rel-L2 | 0/6 | +0.0331 [+0.0188, +0.0606] |
| 3D R1 | native five fixed GLS | Upstream series with fitted shunt | H2 / σ | 0/6 | +0.188 [+0.156, +0.477] |
| 3D R1 | native five fixed GLS | Deep series, no compensation | 材料 Rel-L2 | 0/6 | +0.0207 [+0.0115, +0.0547] |
| 3D R1 | native five fixed GLS | Deep series, no compensation | H2 / σ | 0/6 | +0.229 [+0.121, +0.52] |
| 3D R1 | native five fixed GLS | Deep series, fixed protection | 材料 Rel-L2 | 1/6 | +0.0234 [+0.00316, +0.0552] |
| 3D R1 | native five fixed GLS | Deep series, fixed protection | H2 / σ | 0/6 | +0.244 [+0.0941, +0.512] |
| 3D R1 | native five fixed GLS | Deep series, two-step compensation | 材料 Rel-L2 | 2/6 | +0.00976 [-0.00979, +0.0285] |
| 3D R1 | native five fixed GLS | Deep series, two-step compensation | H2 / σ | 1/6 | +0.165 [+0.0332, +0.297] |
| 3D R1 | native five fixed GLS | Immediate joint RF fit | 材料 Rel-L2 | 6/6 | -0.0142 [-0.0412, -0.00346] |
| 3D R1 | native five fixed GLS | Immediate joint RF fit | H2 / σ | 4/6 | -0.0282 [-0.346, +0.0723] |
| 3D R1 | native five fixed GLS | Fisher-constrained RF fit | 材料 Rel-L2 | 5/6 | -0.0238 [-0.0481, -0.00213] |
| 3D R1 | native five fixed GLS | Fisher-constrained RF fit | H2 / σ | 5/6 | -0.0717 [-0.339, +0.0212] |
| 3D R2 | native five fixed GLS | Stale offline SOLT | 材料 Rel-L2 | 0/6 | +0.154 [+0.0888, +0.213] |
| 3D R2 | native five fixed GLS | Stale offline SOLT | H2 / σ | 0/6 | +2.71 [+1.68, +4.23] |
| 3D R2 | native five fixed GLS | Per-port refresh | 材料 Rel-L2 | 0/6 | +0.0839 [+0.035, +0.14] |
| 3D R2 | native five fixed GLS | Per-port refresh | H2 / σ | 0/6 | +1.78 [+1.5, +2.55] |
| 3D R2 | native five fixed GLS | Seven-state shared-map plug-in | 材料 Rel-L2 | 3/6 | +0.00278 [-0.014, +0.0192] |
| 3D R2 | native five fixed GLS | Seven-state shared-map plug-in | H2 / σ | 2/6 | +0.0257 [-0.0517, +0.0606] |
| 3D R2 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | 材料 Rel-L2 | 0/6 | +0.0532 [+0.0359, +0.212] |
| 3D R2 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | H2 / σ | 0/6 | +1.99 [+1.17, +2.91] |
| 3D R2 | native five fixed GLS | Resistive 4+1, 1% load tolerance | 材料 Rel-L2 | 0/6 | +0.181 [+0.0653, +0.267] |
| 3D R2 | native five fixed GLS | Resistive 4+1, 1% load tolerance | H2 / σ | 0/6 | +2.76 [+2.22, +4.27] |
| 3D R2 | native five fixed GLS | Upstream series | 材料 Rel-L2 | 0/6 | +0.0344 [+0.00998, +0.0651] |
| 3D R2 | native five fixed GLS | Upstream series | H2 / σ | 0/6 | +0.221 [+0.129, +0.55] |
| 3D R2 | native five fixed GLS | Upstream series with fitted shunt | 材料 Rel-L2 | 0/6 | +0.0253 [+0.012, +0.0662] |
| 3D R2 | native five fixed GLS | Upstream series with fitted shunt | H2 / σ | 1/6 | +0.229 [+0.0315, +0.461] |
| 3D R2 | native five fixed GLS | Deep series, no compensation | 材料 Rel-L2 | 0/6 | +0.0263 [+0.0135, +0.0599] |
| 3D R2 | native five fixed GLS | Deep series, no compensation | H2 / σ | 0/6 | +0.198 [+0.152, +0.482] |
| 3D R2 | native five fixed GLS | Deep series, fixed protection | 材料 Rel-L2 | 0/6 | +0.0306 [+0.00469, +0.0517] |
| 3D R2 | native five fixed GLS | Deep series, fixed protection | H2 / σ | 0/6 | +0.225 [+0.076, +0.449] |
| 3D R2 | native five fixed GLS | Deep series, two-step compensation | 材料 Rel-L2 | 0/6 | +0.031 [+0.0119, +0.046] |
| 3D R2 | native five fixed GLS | Deep series, two-step compensation | H2 / σ | 0/6 | +0.215 [+0.101, +0.399] |
| 3D R2 | native five fixed GLS | Immediate joint RF fit | 材料 Rel-L2 | 5/6 | -0.0241 [-0.0411, -0.000274] |
| 3D R2 | native five fixed GLS | Immediate joint RF fit | H2 / σ | 6/6 | -0.0795 [-0.221, -0.0432] |
| 3D R2 | native five fixed GLS | Fisher-constrained RF fit | 材料 Rel-L2 | 5/6 | -0.0194 [-0.038, +0.00161] |
| 3D R2 | native five fixed GLS | Fisher-constrained RF fit | H2 / σ | 6/6 | -0.111 [-0.261, -0.0328] |
| 3D R3 | native five fixed GLS | Stale offline SOLT | 材料 Rel-L2 | 2/6 | +0.0175 [-0.0792, +0.0648] |
| 3D R3 | native five fixed GLS | Stale offline SOLT | H2 / σ | 2/5 | +0.252 [-1.92, +6.79] |
| 3D R3 | native five fixed GLS | Per-port refresh | 材料 Rel-L2 | 5/6 | -0.134 [-0.549, +0.351] |
| 3D R3 | native five fixed GLS | Per-port refresh | H2 / σ | 3/5 | -1.18 [-8.75, +10.6] |
| 3D R3 | native five fixed GLS | Seven-state shared-map plug-in | 材料 Rel-L2 | 2/6 | +0.00421 [-0.0136, +0.0116] |
| 3D R3 | native five fixed GLS | Seven-state shared-map plug-in | H2 / σ | 3/5 | -0.0221 [-0.839, +1.33] |
| 3D R3 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | 材料 Rel-L2 | 5/6 | -0.376 [-0.792, +0.0661] |
| 3D R3 | native five fixed GLS | Resistive 4+1, 0.5% load tolerance | H2 / σ | 2/3 | -16.7 [-18.4, +1.25] |
| 3D R3 | native five fixed GLS | Resistive 4+1, 1% load tolerance | 材料 Rel-L2 | 5/6 | -0.392 [-0.824, +0.0474] |
| 3D R3 | native five fixed GLS | Resistive 4+1, 1% load tolerance | H2 / σ | 3/5 | -1.47 [-17.1, +3.48] |
| 3D R3 | native five fixed GLS | Upstream series | 材料 Rel-L2 | 6/6 | -0.978 [-1.5, -0.49] |
| 3D R3 | native five fixed GLS | Upstream series | H2 / σ | 5/5 | -16.9 [-22.6, -3.13] |
| 3D R3 | native five fixed GLS | Upstream series with fitted shunt | 材料 Rel-L2 | 6/6 | -1.17 [-1.71, -0.687] |
| 3D R3 | native five fixed GLS | Upstream series with fitted shunt | H2 / σ | 5/5 | -25.9 [-29.4, -8.78] |
| 3D R3 | native five fixed GLS | Deep series, no compensation | 材料 Rel-L2 | 6/6 | -1.21 [-1.74, -0.711] |
| 3D R3 | native five fixed GLS | Deep series, no compensation | H2 / σ | 5/5 | -27.1 [-30.4, -9.61] |
| 3D R3 | native five fixed GLS | Deep series, fixed protection | 材料 Rel-L2 | 6/6 | -1.21 [-1.74, -0.7] |
| 3D R3 | native five fixed GLS | Deep series, fixed protection | H2 / σ | 5/5 | -27.3 [-30.3, -9.52] |
| 3D R3 | native five fixed GLS | Deep series, two-step compensation | 材料 Rel-L2 | 6/6 | -1.2 [-1.75, -0.703] |
| 3D R3 | native five fixed GLS | Deep series, two-step compensation | H2 / σ | 5/5 | -27.1 [-30.4, -9.65] |
| 3D R3 | native five fixed GLS | Immediate joint RF fit | 材料 Rel-L2 | 0/6 | +0.526 [+0.159, +0.903] |
| 3D R3 | native five fixed GLS | Fisher-constrained RF fit | 材料 Rel-L2 | 5/6 | -0.154 [-0.551, -0.00466] |
| 3D R3 | native five fixed GLS | Fisher-constrained RF fit | H2 / σ | 2/2 | -8.26 [-14, -2.57] |
| TE R2 | full model | 耦合点偶极 | 材料 Rel-L2 | 0/6 | +0.0119 [+0.00822, +0.0324] |
| TE R2 | full model | 耦合点偶极 | H2 / σ | 2/6 | +0.0141 [-0.00405, +0.021] |
| TE R2 | full model | 删端口反馈 | 材料 Rel-L2 | 0/6 | +0.195 [+0.135, +0.244] |
| TE R2 | full model | 删端口反馈 | H2 / σ | 0/6 | +0.21 [+0.0908, +0.426] |
| TE R2 | full model | 删直接纵向项 | 材料 Rel-L2 | 0/6 | +0.331 [+0.178, +0.427] |
| TE R2 | full model | 删直接纵向项 | H2 / σ | 0/6 | +2.28 [+1.36, +3.23] |
| 3D R2 | full model | 耦合点偶极 | 材料 Rel-L2 | 1/6 | +0.0372 [-0.00535, +0.0451] |
| 3D R2 | full model | 耦合点偶极 | H2 / σ | 1/6 | +0.225 [+0.0416, +0.388] |
| 3D R2 | full model | 删端口反馈 | 材料 Rel-L2 | 0/6 | +0.351 [+0.127, +0.513] |
| 3D R2 | full model | 删端口反馈 | H2 / σ | 0/6 | +5.16 [+2.04, +8.38] |
| 3D R2 | full model | 删跨极化增量 | 材料 Rel-L2 | 0/6 | +0.266 [+0.157, +0.317] |
| 3D R2 | full model | 删跨极化增量 | H2 / σ | 0/6 | +4.74 [+3.59, +7.27] |
| TM Classic | 已知网络，同一科学波 | 固定五态 GLS · DBIM–GN/LM | 材料 Rel-L2 | 1/4 | +0.0208 [-0.00688, +0.0245] |
| TM Classic | 已知网络，同一科学波 | 固定五态 GLS · DBIM–GN/LM | H2 / σ | 1/4 | +2.14 [-0.517, +3.93] |
| TM Classic | 已知网络，同一科学波 | 固定五态 GLS · Port-TSOM | 材料 Rel-L2 | 1/4 | +0.00217 [-0.00257, +0.00481] |
| TM Classic | 已知网络，同一科学波 | 固定五态 GLS · Port-TSOM | H2 / σ | 1/4 | +0.434 [-0.262, +0.676] |
| TM Classic | 已知网络，同一科学波 | 固定五态 GLS · Port-FFT-TSOM | 材料 Rel-L2 | 1/4 | +0.00407 [-0.00194, +0.00486] |
| TM Classic | 已知网络，同一科学波 | 固定五态 GLS · Port-FFT-TSOM | H2 / σ | 1/4 | +0.835 [-0.145, +1.48] |
| TM Classic | 已知网络，同一科学波 | 固定五态 GLS · Shifted-state | 材料 Rel-L2 | 1/4 | +0.0065 [-0.00532, +0.0168] |
| TM Classic | 已知网络，同一科学波 | 固定五态 GLS · Shifted-state | H2 / σ | 1/4 | +1.34 [-1.24, +2.88] |
| TM Strong | 已知网络，同一科学波 | 固定五态 GLS · DBIM–GN/LM | 材料 Rel-L2 | 1/5 | +0.00852 [-0.00583, +0.057] |
| TM Strong | 已知网络，同一科学波 | 固定五态 GLS · DBIM–GN/LM | H2 / σ | 1/5 | +0.903 [-0.828, +6.44] |
| TM Strong | 已知网络，同一科学波 | 固定五态 GLS · Port-TSOM | 材料 Rel-L2 | 2/5 | +0.00493 [-0.00207, +0.0456] |
| TM Strong | 已知网络，同一科学波 | 固定五态 GLS · Port-TSOM | H2 / σ | 0/5 | +0.652 [+0.393, +2.15] |
| TM Strong | 已知网络，同一科学波 | 固定五态 GLS · Port-FFT-TSOM | 材料 Rel-L2 | 1/5 | +0.00444 [-0.000737, +0.0307] |
| TM Strong | 已知网络，同一科学波 | 固定五态 GLS · Port-FFT-TSOM | H2 / σ | 2/5 | +0.399 [-0.681, +1.85] |
| TM Strong | 已知网络，同一科学波 | 固定五态 GLS · Shifted-state | 材料 Rel-L2 | 2/5 | +0.00239 [-0.0109, +0.0194] |
| TM Strong | 已知网络，同一科学波 | 固定五态 GLS · Shifted-state | H2 / σ | 2/5 | +0.405 [-0.657, +2.22] |
| TE R2 | 已知网络，同一科学波 | 固定五态 GLS · DBIM–GN/LM | 材料 Rel-L2 | 1/6 | +0.0216 [+0.00191, +0.0381] |
| TE R2 | 已知网络，同一科学波 | 固定五态 GLS · DBIM–GN/LM | H2 / σ | 2/6 | +0.0122 [-0.00269, +0.0445] |
| TE R2 | 已知网络，同一科学波 | 固定五态 GLS · Port-TSOM | 材料 Rel-L2 | 2/6 | +6.56e-05 [-0.000287, +0.000306] |
| TE R2 | 已知网络，同一科学波 | 固定五态 GLS · Port-TSOM | H2 / σ | 1/6 | +0.0049 [-0.0022, +0.0114] |
| TE R2 | 已知网络，同一科学波 | 固定五态 GLS · Port-FFT-TSOM | 材料 Rel-L2 | 3/6 | +0.0006 [-0.00286, +0.00327] |
| TE R2 | 已知网络，同一科学波 | 固定五态 GLS · Port-FFT-TSOM | H2 / σ | 1/6 | +0.0123 [-0.00761, +0.0349] |
| TE R2 | 已知网络，同一科学波 | 固定五态 GLS · Shifted-state | 材料 Rel-L2 | 3/6 | +0.001 [-0.00399, +0.00411] |
| TE R2 | 已知网络，同一科学波 | 固定五态 GLS · Shifted-state | H2 / σ | 2/6 | +0.00512 [-0.0111, +0.0363] |
| 3D R2 | 已知网络，同一科学波 | 固定五态 GLS · DBIM–GN/LM | 材料 Rel-L2 | 5/6 | -0.0116 [-0.0195, +0.00517] |
| 3D R2 | 已知网络，同一科学波 | 固定五态 GLS · DBIM–GN/LM | H2 / σ | 5/6 | -0.0347 [-0.103, +0.036] |
| 3D R2 | 已知网络，同一科学波 | 固定五态 GLS · Port-TSOM | 材料 Rel-L2 | 1/6 | +2.73e-05 [-5.8e-06, +4.32e-05] |
| 3D R2 | 已知网络，同一科学波 | 固定五态 GLS · Port-TSOM | H2 / σ | 3/6 | +0.0016 [-0.0136, +0.013] |
| 3D R2 | 已知网络，同一科学波 | 固定五态 GLS · Port-FFT-TSOM | 材料 Rel-L2 | 2/6 | +2.84e-05 [-8.05e-05, +0.000274] |
| 3D R2 | 已知网络，同一科学波 | 固定五态 GLS · Port-FFT-TSOM | H2 / σ | 3/6 | -0.000831 [-0.0194, +0.00561] |
| 3D R2 | 已知网络，同一科学波 | 固定五态 GLS · Shifted-state | 材料 Rel-L2 | 2/6 | +7.92e-05 [-0.000103, +0.000446] |
| 3D R2 | 已知网络，同一科学波 | 固定五态 GLS · Shifted-state | H2 / σ | 5/6 | -0.0082 [-0.0209, +0.00448] |
| TM Classic | DBIM–GN/LM | Port-TSOM | 材料 Rel-L2 | 1/4 | +0.066 [-0.00766, +0.0837] |
| TM Classic | DBIM–GN/LM | Port-TSOM | H2 / σ | 1/4 | +5.15 [-1.41, +17.5] |
| TM Classic | DBIM–GN/LM | Port-FFT-TSOM | 材料 Rel-L2 | 1/4 | +0.0766 [-0.00961, +0.0811] |
| TM Classic | DBIM–GN/LM | Port-FFT-TSOM | H2 / σ | 1/4 | +5.76 [-0.684, +19.1] |
| TM Classic | DBIM–GN/LM | Shifted-state | 材料 Rel-L2 | 1/4 | +0.0448 [-0.00426, +0.0572] |
| TM Classic | DBIM–GN/LM | Shifted-state | H2 / σ | 1/4 | +4.68 [-0.438, +13.2] |
| TM Strong | DBIM–GN/LM | Port-TSOM | 材料 Rel-L2 | 1/5 | +0.0743 [-0.161, +0.251] |
| TM Strong | DBIM–GN/LM | Port-TSOM | H2 / σ | 1/5 | +2.15 [-2.96, +27.7] |
| TM Strong | DBIM–GN/LM | Port-FFT-TSOM | 材料 Rel-L2 | 1/5 | +0.07 [-0.16, +0.232] |
| TM Strong | DBIM–GN/LM | Port-FFT-TSOM | H2 / σ | 2/5 | +0.579 [-4.75, +25.3] |
| TM Strong | DBIM–GN/LM | Shifted-state | 材料 Rel-L2 | 1/5 | +0.0427 [-0.0155, +0.0555] |
| TM Strong | DBIM–GN/LM | Shifted-state | H2 / σ | 1/5 | +4.01 [-0.582, +20.2] |
| TE R2 | DBIM–GN/LM | Port-TSOM | 材料 Rel-L2 | 0/6 | +0.368 [+0.182, +0.465] |
| TE R2 | DBIM–GN/LM | Port-TSOM | H2 / σ | 0/6 | +2.71 [+1.76, +4.45] |
| TE R2 | DBIM–GN/LM | Port-FFT-TSOM | 材料 Rel-L2 | 1/6 | +0.0439 [-0.025, +0.0897] |
| TE R2 | DBIM–GN/LM | Port-FFT-TSOM | H2 / σ | 0/6 | +0.756 [+0.544, +1.05] |
| TE R2 | DBIM–GN/LM | Shifted-state | 材料 Rel-L2 | 2/6 | +0.0371 [-0.0314, +0.0753] |
| TE R2 | DBIM–GN/LM | Shifted-state | H2 / σ | 0/6 | +0.741 [+0.52, +1.01] |
| 3D R2 | DBIM–GN/LM | Port-TSOM | 材料 Rel-L2 | 0/6 | +0.328 [+0.294, +0.363] |
| 3D R2 | DBIM–GN/LM | Port-TSOM | H2 / σ | 0/6 | +6.08 [+5.82, +9.69] |
| 3D R2 | DBIM–GN/LM | Port-FFT-TSOM | 材料 Rel-L2 | 0/6 | +0.241 [+0.206, +0.275] |
| 3D R2 | DBIM–GN/LM | Port-FFT-TSOM | H2 / σ | 0/6 | +3.01 [+2.5, +4.4] |
| 3D R2 | DBIM–GN/LM | Shifted-state | 材料 Rel-L2 | 0/6 | +0.237 [+0.202, +0.268] |
| 3D R2 | DBIM–GN/LM | Shifted-state | H2 / σ | 0/6 | +2.95 [+2.45, +4.11] |

[逐类数学机制及来源](../FAILURE_MECHANISMS_ZH.md) · [逐件原始结果](UNIFIED_MAIN_TABLE.csv)
