# 同石胚的 D-NIE 等价行权重对照

在独立的开发输出中对照 R2 的有符号最小极大实数移位与恒定 $\gamma$ 的 D-NIE 等价状态行权重。两臂沿用 R2 的精确输运电流表达、源掩码、实材料盒、弱先验和无损候选筛选。两臂保留同一石胚，不刷新背景，阶段间在同一嵌套傅里叶空间传递当前状态。

令 $m=b+d$。恒定 $\gamma$ 的行权重写成
$$
t_i=\frac{\gamma}{1+\gamma b_i},\qquad
\frac{t_i}{1+t_i d_i}=\frac{\gamma}{1+\gamma m_i}.
$$
因此只替换残差行权重，并同时使用相应的精确实材料读出。维持 R2 原来的电流 $\gamma_J=6$ 和三阶段材料 $\gamma_m=(6,2,.5)$。右侧正分母由公共非负材料盒保证。D-NIE 权重臂的真实盒分母下界逐阶段见回执；R2 通用的 .25 安全门元数据在该对照中不作为判定。这个对照用于比较等价权重，未实现原论文 LPFM、参考测量协议或原生迭代日程。独立数组检查的三种权重最大相对误差为 $3.26\times10^{-15}$。 [行权重恒等式回执](verification/dnie_weight_identity.json)

预先指定四份历史开发观测，逐件同机、单工作进程轮转两臂。沿用开发墙钟 12/18/35 秒、每阶段最多 36 次更新、每 12 步及阶段边界审计。本次复算不读取材料真值，完整数组与账本保存在试验目录，离线材料评分另由封存后的评分器执行。 [冻结执行合同](runs/dnie_weight/RUN_START.json)

## 完成的公开端口比较

四组起始石胚数组逐元素相同。每臂都完成 108 次更新；每对 FFT 总数完全相同。实际总墙钟 41.81 秒、工作进程 CPU 14.78 秒，八次运行全部封存且无失败。 [配对复核](verification/dnie_weight_comparison.json)

|开发观测|共同石胚|R2 有符号移位 Φ|D-NIE 等价权重 Φ|两臂各自 FFT|
|---|---|---:|---:|---:|
|va1_dev_000__full10|包络|.02552533|.00803657|13,635|
|va1_dev_001__half10|空气|.21664584|.21664584|6,825|
|va1_dev_002__full10|高斯|.27645954|.21151614|13,635|
|va1_dev_003__half10|空气|.20859017|.20858811|6,825|

同石胚的两个非空气配对上，D-NIE 等价权重获得更低原端口目标。空气配对差异不超过 $2.1\times10^{-6}$ 的绝对 Φ；两种权重在空气中的精确代数相同。这四件开发观测只比较权重选择和公开拟合，材料结论需另读配对离线评分。 [封存账本](runs/dnie_weight/RUN_RECEIPT.json)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  ../../../Gaussian/.venv_nn/bin/python run_track.py development r2 runs/dnie_weight_replay \
    --workers 1 --wall 12 18 35 --updates 36 --audit-stride 12 \
    --arms carve_no_refresh carve_dnie_weight \
    --ids va1_dev_000__full10 va1_dev_001__half10 va1_dev_002__full10 va1_dev_003__half10
../../../Gaussian/.venv_nn/bin/python verify_dnie_weight.py --run runs/dnie_weight_replay --out runs/dnie_weight_replay/verification_comparison.json
```
