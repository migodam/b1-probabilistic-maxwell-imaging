# Fresnel 原件与两组留出重放

Institut Fresnel 测量发布于 IOP 两期原文附录。需要本地保管作者提供的 .exp 原件，未随本项目派生报告重发。2001 的八个文件由 IOP 原附件页单独提供。2005 文件由 IOP 公共 beta 镜像的 supp.zip 提取，目录保留 8 个成员。没有发现两期官方附件提供 MAT 文件。给数据根目录下的子目录命名为 2001_iop_17_6_301 与 2005_iop_21_6_S09。 [2001 数据附件](https://iopscience.iop.org/article/10.1088/0266-5611/17/6/301/data) · [2005 数据附件](https://beta.iopscience.iop.org/article/10.1088/0266-5611/21/6/S09/data)

运行需要 Python 3.11 或更高版本、NumPy、SciPy、threadpoolctl 和 Matplotlib，以及同一仓库的 research/research_max_struct_r8 源码。Mac 外置盘原实验从 Inv_SLAM 根目录执行。发布仓库中使用本文件所在目录代替以下 shell 的 measured_dir，并用 run_phaseless.py 所在目录代替 run_dir。

~~~sh
run_dir=.artifacts/breakthrough_20261202/dir5_phaseless_and_rf_cal
measured_dir="$run_dir/measured"
raw_dir=research/delegated/a2_literature/data
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

python -B "$measured_dir/prepare_fresnel.py" --raw "$raw_dir"
python -B "$measured_dir/audit_fresnel.py" --raw "$raw_dir"

python -B "$run_dir/run_phaseless.py" "$measured_dir"/online/amplitude_only/*.npz \
  --out "$run_dir/5a_online/measured_primary" \
  --arms phaseless_csi phaseless_dbim phaseless_hard_cie phaseless_som phaseless_soft_cie \
  --workers 3 --cpu-budget 12
python -B "$run_dir/run_phaseless.py" "$measured_dir"/online/coherent_ceiling/*.npz \
  --out "$run_dir/5a_online/measured_coherent" --arms coherent_dbim \
  --workers 1 --cpu-budget 12

python -B "$run_dir/run_phaseless.py" "$measured_dir"/online/amplitude_only/*.npz \
  --out "$run_dir/5a_online/measured_primary" --arms phaseless_soft_cie_amplitude \
  --workers 1 --cpu-budget 12
python -B "$run_dir/run_phaseless.py" \
  "$measured_dir"/online/blank_calibration_sensitivity/fresnel_2005_FoamDielExtTM__6GHz__total_blank_coherent.npz \
  --out "$run_dir/5a_online/measured_blank_sensitivity" --arms phaseless_dbim phaseless_soft_cie \
  --workers 1 --cpu-budget 12

python -B "$run_dir/run_phaseless.py" \
  "$measured_dir"/online/amplitude_only/fresnel_2005_FoamDielExtTM__2to8GHz_joint__total.npz \
  --out "$run_dir/5a_online/measured_equal_cpu_secondary" \
  --arms phaseless_csi phaseless_dbim phaseless_soft_cie --workers 1 \
  --cpu-budget 8 --joint-steps 10000 --dbim-steps 10000

python -B "$measured_dir/seal_fresnel.py" --with-equal-cpu
python -B "$measured_dir/score_fresnel.py" --seal "$measured_dir/FRESNEL_PREDICTION_SEAL.json"
python -B "$measured_dir/blank_power_diagnostic.py"
python -B "$measured_dir/report_fresnel.py"
python -B "$measured_dir/export_fresnel_predictions.py"
~~~

原案例使用真空波数、24 × 24 等面积圆格核、0.16 m 的 2001 成像方框和 0.20 m 的 2005 方框。标签覆盖 5 个不同的实物配置。同一构件可能复用，数据可支持明确实物配置上的回顾性物理预测比较。对同一个配置，样本频率、方位和拆分属于配对读数。4f 版本的同类原件、其他极化和金属目标只做 provenance 盘点。

数据准备时将有物体原始总场与空场保存在本地 offline 文件。复场约定统一取共轭。输入审计独立按原始十进制字段重读原件，按实际坐标重做端口轨道，再按每源空场模重建严格幅度模型。反演程序的每次调用只读取具体的 online 功率输入。补充的独立空场标定灵敏度文件放在独立目录，保留只用空场相位的 R8 多极照明。带训练物体相位的全相干对照使用独立目录和命令。

原始门限为每个路线 12 CPU 秒及各自的迭代上限，实际费用由运行回执给出。留出评分输入为封存实介电图，先用独立双精度稠密实现全面重建端口场，再读取两组实测复场。核验逐频记录独立解的线性方程缺陷，以及与反演程序保存预测的差。未见源整列均未输入物体功率，未见接收的物理位置始终从训练接收半圆排除。未见源和未见接收跨组也去掉了互易端口。测量复相位从未被用于选择评估的终点。
