# 复现与数据

程序只依赖 Python 3.10 或更高版本、NumPy、SciPy 和 Matplotlib。发布包包含四件标本的完整宽带观测、每次图像反演的端点与计费、限制切面和 Jacobian 数组、原始统计和绘图代码。代码是二维标量 TM 的共同机制实验实现。Chew–Wang DBIM 和 Chew–Lin 跳频定义用于构建对照，源数、材料盒与停机量服从本轮共同合同。

[下载完整复现 ZIP](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/multifrequency-loss-dispersion-20261202/multifrequency-loss-dispersion-20261202.zip) · [冻结合同](DESIGN_ZH.md) · [研究交接](handoff.html)

## 从保存的复场重画

在解压目录进入 source，复用并排的 results。工作目录选项目外置盘或可容纳生成件的其他盘。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python summarize.py ../results
python figures.py ../results
~~~

- observations 下的每件 geometry NPZ 有实际节点、强弱掩码分数、种子生成的标准噪声向量与收发索引。每份观测 NPZ 按频、接收、照明排列，保留 clean、noise、observed、region_q。用 acquisition.json 读取公共绝对噪声和总能量。
- images 按完整观测 ID 和方法组织。NPZ 有 q、truth、positions、weights、pred 和物性系数。跳频文件另外存 prefix、prefix_pred。对应 JSON 有每频图像指标、两套留出复场、全部已接受目标轨迹和费用。原频评分使用无附加虚拟吸收的离散波动算子。
- basins 下对象与导电级的 NPZ 有原始目标曲面 obj、轴、网格下降标签和场增益。JSON 有已知区域的弱核探针、代表性连续复核，及虚拟的 25 起点配对重放。两种壳腔额外有细网格和频谱扫频。
- spectra 下每件有已白化切线、无量纲同一 χ 范数谱、物理尺度谱、单频谱与条件投影。复杂场白化先按实虚各分量的标准差，再堆成实行。右零空间和小奇异方向可由原数组重算。
- cavity_spatial_probe.json 从保存的区域切线和图像基切线重算强区空间自由度与弱区目标的补偿。计算只读取保存的数组。
- summary.json、dispersion_thresholds.csv 复算自这些数组。grid_qualification.json 与 ports NPZ 上的差分独立保存。成稿的四张编号图和同色标材料图在 source/figures，重新运行会写入 results/figures。

## 全量重跑

建议先用与下例等同的独占目录。波动离散、初始化、正则、约束、16 个单频正演调用上限、局部极小验证预算、随机数与拓扑门均来自源码和冻结合同。机器负载会影响实际墙时。

~~~bash
out=../rerun
mkdir -p "$out"
python wave.py > "$out/wave_audit.json"
python wave.py --permutations > "$out/wave_factorization_audit.json"
python roi_wave.py > "$out/exterior_audit.json"

python observe.py "$out"
for name in separated closed_shell open_cavity multibody_3p5l; do
  python observe.py "$out" --endpoint-control "$name"
  python invert.py "$out" --name "$name" --mode all
  python invert.py "$out" --name "$name" --mode endpoint
  python spectra.py "$out" --name "$name"
  python basins.py "$out" --name "$name" --mode loss
  python basins.py "$out" --name "$name" --mode virtual
  python basins.py "$out" --name "$name" --mode direct-work
done
for name in closed_shell open_cavity; do
  python basins.py "$out" --name "$name" --mode loss --fine
  python basins.py "$out" --name "$name" --mode resonance
done
python spatial_probe.py "$out"
python qualify.py "$out"
python summarize.py "$out"
python figures.py "$out"
~~~

逐频独立 DBIM 每频重新起步。跳频 DBIM 的每频在线只读取该频训练阵列。联合共享两种物性律的反演同时读取同一训练阵列的六频观测。重算图像光谱和盆另读取真值，属于离线机制计算。
