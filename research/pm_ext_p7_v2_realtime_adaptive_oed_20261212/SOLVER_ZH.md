# 四频全波终局与独立复核

采集完成后，各臂丢弃控制器的定位与方差状态，独立从 $x_i=0.025$ 出发。每步重解原 12³ 三维矢量体积分方程，再将同一频率的开路场用于所有已买到的三态加载。新接收端和 4.6 GHz 原波都不参与求解。无论成像时实际用了哪些码，预测 H1 和 H2 都用母本固定的 24 码。

[预设合同](FREEZE_ZH.md) · [终局代码](converge.py) · [验证代码](converge_test.py) · [上层作业与封存](run_open.py)

## 数据、精度与计算路径

在每个频率 $f$ 和每个已采码 $c$，取四口互易上三角十个独立复数。以 $r_{fc}=\operatorname{vech}(F_{fc}(x)-y_{fc})$ 记复残差。$D$ 逐条取立方网格六邻边之差，每条无向边只取一次。最终目标为

$$
F(x)=\frac{1}{2\times1920}\left(
\sum_{f,c}\frac{\|r_{fc}\|^2}{\sigma_{fc}^2}
+0.15\|x\|^2+3\|Dx\|^2\right),\qquad x\in[0,5.5]^{1728}.
$$

这里 $\sigma_{fc}$ 是**每一实分量**的实际热噪标准差。串行延迟若只扣除下一批的积分时间，相应权重也只改下一批。所有预算沿用母研究常数 1920，正则与数据同时归一化。射频参考面、损耗模型和名义开关由母研究 [contract.py](../port_maxwell_highres_3d_benchmark_20261211/contract.py) 与 [physics.py](../port_maxwell_highres_3d_benchmark_20261211/physics.py) 给定。

使用 $1\to2\to4$ 个最低频率续拓。前两阶段分别最多 7、9 次试步，另各算一次入口。热身时对每实分量噪声施加 $6.70\times10^{-4}$ 下限，降低低频不充分数据对初始化的牵引。四频阶段移除此下限，按实际噪声重算。支持 K 为 8、12、16 或 24，所有阶段在全部 1,728 个体素上求解。这里的稳定权重只用于热身，不能当成新估计的物理噪声。

在本机 M4 上，前向传播可调用上一轮的 [四右端向量化卷积](../pm_ext_p7_adaptive_codebook_20261212/green12.cpp)。每个试步含开路全波和原方程残差检查，包含最终被拒绝的试步。单个状态要求残差不超过 $10^{-5}$。通过互易切线把加载波对裸网的实雅可比与裸网对实材料的雅可比相乘。每次新接受点构造稠密双精度正规矩阵，利用小型自由集的 Cholesky 分解解盒约束二次子问题。拒绝时沿用同一切线。与固定次数的 TRF 评估比较时，需要同时注明求解器和终止规则差异。

## 怎样判定收敛

记 $J$ 为白化并除以 $\sqrt{1920}$ 后的实数据雅可比，$g=\nabla F(x)$，$H=J^\top J+(0.15I+3D^\top D)/1920$。局部无阻尼模型为 $q(p)=g^\top p+p^\top Hp/2$。实际试步额外使用 $\mu\|p\|^2/2$ 促使远离线性区时的步长收缩。每阶段从 $0.45F(x)/1728$ 启动阻尼，按实际下降与无阻尼模型预计下降之比 $\rho$ 调整，只有 $\rho>0.05$ 且预计下降为正时接受。活跃集循环时保留可行下降解，必要时对投影对角梯度方向作精确一维二次最小化。

**收敛判据独立于试步阻尼。** 在当前已验收的终点上重做无阻尼盒二次问题，得到可行近似步 $p$。令 $z=x+p$，$h=g+Hp$，$m=0.15/1920$。由于 $H\succeq mI$，一切可行修正 $d$ 都满足

$$
q(p+d)\ge q(p)+h^\top d+\frac m2\|d\|^2.
$$

对右侧在 $z+d\in[0,5.5]^{1728}$ 上取最小，得 $d_* = \Pi(z-h/m)-z$。因而**无阻尼 GN 模型所能提供的最大下降**满足

$$
-\min_{x+v\ \text{可行}}q(v)
\le -q(p)-h^\top d_*-m\|d_*\|^2/2.
$$

即使活跃集内解提前停止，该上界在精确算术下仍成立。数值实现计算非负的修正项和上界，保留双精度舍入误差。每个四频终点须同时通过以下三项和原方程门槛。

|输出|定义|上限|
|---|---|---:|
|`model_drop_bound`|上式右边除以当前目标 $F(x)$|$10^{-5}$|
|`model_step`|$\|p\|_2/\max(1,\|x\|_2)$|0.003|
|`kkt`|$\|x-\Pi(x-\operatorname{diag}(H)^{-1} g)\|_\infty/\max(1,\|x\|_\infty)$，其中按对角元逐项除|0.001|

原始未缩放投影梯度无穷范数另记入 `kkt_raw`。最后实际接受步及实际下降另记入 `step`、`rel_drop`。较大的阻尼可能令实际步很短，单凭实际步变短不作停机结论。上述上界只约束当前切线和正则化构成的二次模型。它不能排除远离终点的非线性下降或其他物理解。

四频每段最多 100 次试步。达到证书时标记 `model_certificate`。达到分段上限为 `segment_limit`，连续拒绝 12 次为 `stalled`，没有下降方向为 `no_descent`。后三者保留材料、预测和全部费用，并判为尚未收敛。续算仅需上一段完整结果和**完全相同**的观测、码、热噪与留出几何。续算保留最后接受的材料与下一次阻尼，并在段入口重新解场。单精度迭代场的初始猜测会改变，不能假设与连续执行逐位一致。每段保留 H1、H2 的生成费用。实际调度与续算规则见 [run_open.py](run_open.py)。

## 复核和使用

`fit` 在与重建隔离的几何上正演原 24 码的 H1 与 H2。独立 `audit` 禁用向量化替代，使用父研究 SciPy 卷积和无初始缓存的开路场重算完整四频目标、无阻尼证书、训练波、裸网和 H1、H2 预测。单独记录 `audit_ok` 与 `converged`。前者要求原残差和各组相对复波差不高于 $10^{-5}$，两次目标值相对差不高于 $2\times10^{-4}$。后者要求独立重算的模型证书通过。记录一次数值收敛要求原求解与独立重算均通过。整个过程不需要读取任何实际留出测量。

从项目根运行。Apple Silicon 预先在当前实验目录编译 `green12.dylib`，Linux 或其他平台使用 `P7_SIMD=0` 和父 SciPy 卷积即可。Python 环境需要 NumPy 与 SciPy。

```sh
V=research/pm_ext_p7_v2_realtime_adaptive_oed_20261212
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export P7V2_RUN="$PWD/.artifacts/pm_ext_p7_v2_realtime_adaptive_oed_20261212"
mkdir -p "$P7V2_RUN"
clang++ -O3 -ffp-contract=fast -std=c++17 -dynamiclib \
  research/pm_ext_p7_adaptive_codebook_20261212/green12.cpp -o "$P7V2_RUN/green12.dylib"
export P7_SIMD=1
python3 "$V/converge_test.py"
```

验证使用母本 `pm_highres3d_20261211_four_cubes_70_coded` 合法波。K 小于 24 时，仅对接口测试使用截短波及人工扰动的异方差权重。它们不进入正式成像对照。按 5 维盒的 243 种面状态穷举验证无阻尼下降上界，并与母研究独立矩阵无关算子逐项加权后比较四种 K 的目标、梯度和正规矩阵作用。开发例完整记录在 `solverdev/tests.json`。

在本轮脚本目录下直接调用。以下示例代码由上层程序提供合法的四个参数。

```python
from converge import fit, audit
from study import load, write_npz

z = fit(codes, y, sigma, held_codes)
write_npz(path, **z)
if not z["converged"]:
    z = fit(codes, y, sigma, held_codes, resume=load(path), max_trials=100)
    write_npz(path, **z)
a = audit(codes, y, sigma, held_codes, z)
passed = bool(z["converged"] and a["audit_ok"] and a["converged"])
```

- `x` 是最后接受材料。`x_ref`、`x40` 为前 16、40 个四频试步内的最后接受材料，不含阶段入口。若提前停止，两者可等于终点。`x_ref_trials` 和 `x40_trials` 是实际所达前缀。由于求解器有差异，不能把这两个点等同于上一轮的 TRF 端点。
- `stage_*` 登记各段入口后到出口的求解次数、终点、停止和时间。`trace_*` 包括全部入口及试步，计数实际接受更新时须取 `trace_accepted & ~trace_entry`。拒绝点未组装正规矩阵，故 KKT 两列只对接受行有意义。逐频方程残差未使用频率的槽位填零。
- `setup_s` 是进程本次增量装配与输入检查。`fit_s`、`predict_s` 分别登记求解和终端预测墙钟。`cpu_s` 与 `mvp` 包含两者及以前各段，后者按实际体算子列计。独立复核时长和卷积数另计。训练波、逐码噪声和名义码的原始副本 `input_*` 限于重复性及续算同源性核验。

### 开发复核结果

在上述已曝光四立方体 70 dB 的合法训练波上，12 个小盒二次问题逐一穷举的真降量与上界最大绝对差为 $7.11\times10^{-15}$。四档异方差权重验证中，目标、梯度和正规矩阵作用相对母研究实现的最大差分别为 $2.23\times10^{-16}$、$1.22\times10^{-15}$ 与 $1.28\times10^{-15}$。模拟一次 8 码作业首段到达 1 步上限，保存后重新载入续算。故意改动热噪标准差时续算被拒绝。下表列四个接口测试的标量，两次独立计算均达到收敛判据。最后两列仅比较两种实现的预测，未接触留出测量。

|K|含热身与入口的评估数|四频试步|缩放 KKT|模型步长|模型下降相对上界|H1 复算相对差|H2 复算相对差|
|---:|---:|---:|---:|---:|---:|---:|---:|
|8|31|11|1.08e−4|0.00121|3.66e−6|4.91e−8|7.06e−8|
|12|29|10|1.96e−4|0.00192|8.99e−6|9.38e−8|1.97e−7|
|16|30|11|2.24e−4|0.00120|3.63e−6|1.17e−7|1.01e−7|
|24|29|10|2.83e−4|0.00129|4.04e−6|7.27e−8|9.55e−8|

## Windows x64 交叉编译

[构建脚本](build_windows_green.py) 从 P7 的四右端卷积源码导出独立 C++ 实现。复数布局为两个连续 float，预存 24 个负指数旋转因子，保留原 FFT 循环及 `apply12` 接口。用 Zig 0.14.1 的 Clang、栈探测实现与 LLD 交叉生成 PE32+ x86-64，开启 AVX2 和 FMA。输出具有唯一导出符号 `apply12`。Windows 库沿用 `green12.dylib` 文件名，便于 P7 的 `ctypes.CDLL` 直接调用。该文件只能用于相应的 Windows 机器。

在前述项目根及 `P7V2_RUN` 下执行下面的 macOS 命令。使用现成 Zig 时可传 `--zig /absolute/path/to/zig` 并略过安装。

```sh
A="$P7V2_RUN/solverdev"
mkdir -p "$A"
TMPDIR="$A" PIP_CACHE_DIR="$A/cachepip" python3 -m pip install \
    --target "$A/vendor" --no-deps ziglang==0.14.1
python3 "$V/build_windows_green.py"
```

把 `solverdev/green12.dylib` 放入 Windows 作业自己的 `P7V2_RUN` 根目录。先运行 [test_green.py](test_green.py) 检查独立随机场与本机 SciPy 参考差异，随后使用同一 `P7_SIMD=1` 的求解接口。

**构建勘误。** 首个交叉编译版本把 FFT 旋转因子虚部的负号写成正号，在 Windows 随机场检查中失败，应作废。把同一版适配源码在 M4 上原生编译后，2.4 和 4.2 GHz、4/16/18 个右端对 SciPy 的相对差为 0.686–0.945。修正负号并加入源码符号与复指数检查后，六个 M4 对照相对 SciPy 的最大差为 $1.60\times10^{-7}$，相对原 P7 向量化卷积的最大差为 $1.06\times10^{-7}$。适配源码的本地复算和 Windows 二进制执行须分别追踪，作业的最终物理复核仍由独立 SciPy 重算。

在主线程保存的 Windows i9 随机场回执中，首版 2.4 GHz 相对差达 0.6902，触发拒绝。修正版 2.4/4.2 GHz 对独立原算子的相对差分别为 $1.3231\times10^{-7}$ 和 $1.4743\times10^{-7}$，均通过 $3\times10^{-7}$ 门槛。18 个右端的单次体卷积耗时由 SciPy 的 15.58/15.55 ms 降至 2.47/2.46 ms。这里比较的是一次卷积，不能据此声称整次全波反演或控制器同倍提速。
