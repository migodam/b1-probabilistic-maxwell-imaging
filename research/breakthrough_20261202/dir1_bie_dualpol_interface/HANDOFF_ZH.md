# DIR1 双极化界面研究交接

以中文报告的主结果为引用依据。已知连续界面的正演精度、由全盲数据恢复界面的表现，以及实测端口预测使用各自的回执。五件历史材料和 Fresnel 装配已公开，新队列的 16 件材料提供独立材料级重复。

## 从结果回到原始观测

- [主报告](index.html)列出错例、同色标图、双留出、16 件效应与裁决。[预登记合同](design.html)保存实际预算和物理形态线。
- [比较矩阵](evidence/matrix.csv)按每观测列 TM 与双极化 BIE、Soft-CIE、NIE、DBIM、墙钟和选点。原数据及端口均在[复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/dir1-bie-dualpol-interface-20261202)。暗室源件走原作者入口。
- [Astra Max 理论](theory.html)分开形状、区域介电率、有限拓扑提案和等端口谱。Astra 负责理论与裁决，Sol 工程组完成代码、数值、独立核验与复现。[科研裁决](verdict.html) · [双精度验收](verification.html)

## 复算边界

`run/online_input` 包含匿名带噪训练。`run/online_predictions` 保存修正样条判定后的最终方法，只有截止前完成的候选可以入选。`run/held_predictions` 的新队列端口预测只用已封存材料和公开收发坐标；之后与离线参考比较。

`run/defect_v1` 保留首次执行的 88 条轨迹、历史评价和无效样条。版本修正前后的证据各自可追溯。F05C 单 TM 的序列化失败原目录和等时复跑也一并留存。BIE 的高精度线性残差、连续轮廓几何合法性和独立物理端口差分别核对。

形态工程结论以固定初始化和墙钟为范围。局部谱可解释给定界面附近的可见性；新队列才用于检验多连通盲恢复。对明显渐变介质，报告包含实测模型失配的反例和允许的低阶内部扰动构造。[复现入口](reproduce.html)
