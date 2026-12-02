# 同一个闭壳错误顶点在无损与固定损耗模型下的独立证明

**在 32² 逆网格和同一份 2.5λ、360°、10% 噪声复测量上，无损模型也有严格错误局部极小。** 顶点中有 1,020 格材料为 0，四格为盒上界 3。两种模型中，顶点沿 1,024 个可行坐标方向移动的原频目标一阶导数全部严格为正，且同一个已存可行材料具有更低目标。因而改用无损材料后可以直接检验算法是否跨过这一坏点。计算只读先前公开的离散证书包，在本轮盲解评分之前完成。[冻结输入](https://raw.githubusercontent.com/migodam/b1-probabilistic-maxwell-imaging/main/research/tm_information_boundary_20261202/astra_vertex_inputs.npz) · [完整区间及 2,048 条斜率](closed_shell_vertex_audit.json)

|固定材料律|最小向盒内斜率|最大向盒内斜率|顶点目标|384 格非零的同一可行材料目标|
|---|---:|---:|---:|---:|
|$\chi=m$|0.001451957327|0.003446336188|0.451350360846|0.018309238477|
|$\chi=(1+0.05i)m$|0.001204814740|0.003198487168|0.449523229758|0.005488639915|

这里 $\Phi(m)=\|F(m)-Y\|_F^2/(2\|Y\|_F^2)$，空气目标为 0.5。表中小数已舍入，JSON 保留 160-bit Arb 包围区间及严格的外包有理数界。无损和固定损耗的坏点阈值分别为 0.451350360846 和 0.449523229758，判定具体候选时比较各自区间与候选的复算误差。尤其在这两数中间，按相同阈值评分会改变“跨过坏点”的判断。一次跳到更低的目标仍需分别报告孔腔结构和最终端口预测。

两个合同的唯一最小斜率均在零起始索引 529，最大斜率分别在 590 和 803。将固定损耗的两个极值、顶点目标及竞争者目标重新与旧 128-bit 区间比对，四对区间全部相交。Mac 单线程无损、固定损耗分别耗用 6.28、7.07 CPU 秒，实付墙钟分别为 75.36、90.51 秒。

## 推导与证据边界

令 $A$ 为四个上界像素，$z=1+it$，$t$ 取 0 或存档的二进制浮点 0.05，$D_A=\operatorname{diag}(z m_A)$。取 $T=D_A(I-G_{AA}D_A)^{-1}$，则全波总场 $Q=E+G_{:A}TE_A$，从微扰电流到端口的有效接收矩阵为 $S_{\rm eff}=S+S_{:A}T G_{A:}$。在登记的均匀互易离散上 $G_{A:}=G_{:A}^{\mathsf T}$。对残差 $r_{rs}=F_{rs}-Y_{rs}$，向材料增大的坐标导数为

$$
\partial_j\Phi =
\operatorname{Re}\left(z\sum_{r,s}\overline{r_{rs}}
[S_{\rm eff}]_{rj} Q_{js}\right)/\|Y\|_F^2 .
$$

下界像素以 $+\partial_j\Phi$ 为向盒内斜率，上界像素以 $-\partial_j\Phi$ 为向盒内斜率。若最小值 $c>0$，则对任意可行小位移 $h$ 都有 $\nabla\Phi\cdot h\ge c\|h\|_1$。四格激活的离散正演子块经过可逆性核验，目标在该点附近可微，余项 $o(\|h\|)$ 给出严格局部极小。对 384 格可行材料的独立块求解进一步证明其非全局性。原输入是已公布的 Green、入射、接收、读数及固定可行竞争者。证明针对这些二进制输入的有限维原频模型，竞争者仅用于科研裁决。新算法没有接触这个材料。[旧 5% 证书](https://github.com/migodam/b1-probabilistic-maxwell-imaging/blob/main/research/tm_information_boundary_20261202/astra_vertex_certificate.json)

## 复算

在有 NumPy 与 python-flint 0.9.0 的 Python 环境中，从项目根运行。计算固定使用一条 Arb 线程和 160-bit 精度。

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python .artifacts/breakthrough_20261202/dir3_sampling_routed_ap/closed_shell_vertex_audit.py
~~~

默认只查找并读取上述已发布输入。可用 --input 明确指定同一 NPZ。脚本不会生成新观测或改写历史证书。[复算脚本](closed_shell_vertex_audit.py)
