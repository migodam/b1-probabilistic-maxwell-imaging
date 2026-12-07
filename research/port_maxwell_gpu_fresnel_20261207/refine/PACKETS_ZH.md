# 从 Fresnel 原始文件复算 T4 实验

数据和解算器的版本已经登记在实验手册。下列命令从仓库根目录执行。GPU 作业仅需要上线包。仪器校准和留出评分使用独立目录保存标准和原始复波。

## 在评分端分包和定标

通过 IOP 随文数据页取四件物体的 PP 和 TP 原文件。某些镜像会改 TXT 头或换角度，保留原始文件名和第一列至第十列。 `fresnel_split.py` 对几何、频点、重复通道和饱和值做入库验证。 [IOP 文件](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/data)

```bash
project=research/port_maxwell_gpu_fresnel_20261207
casework=/path/to/fresnel3d
python "$project/fresnel_split.py" --raw "$casework/raw" --fetch \
  --audit "$casework/file_audit.json" --online "$casework/online/raw_difference" \
  --vault "$casework/scorer" --observation raw_difference
python "$project/fresnel_split.py" --raw "$casework/raw" \
  --audit "$casework/file_audit_iop.json" --online "$casework/online/iop_processed" \
  --vault "$casework/scorer_iop" --observation iop_processed
python "$project/refine/twospheres_calibrate.py" "$casework/scorer" "$casework/standard"
cp "$casework/standard/raw_difference.json" "$casework/online/raw_difference/calibration.json"
cp "$casework/standard/iop_processed.json" "$casework/online/iop_processed/calibration.json"
```

两个评分目录均保存相同键和两种实测复波。选择任一目录完成两种评分。在线两视图各含校准和观测标签、三份拟合及三份仅含键的预测设计。上传压缩包时使用 `blind_online/<视图>/<文件>` 的布局。 [冻结条件](FREEZE_ZH.md)

## 在同一张 T4 上运行

Colab 运行时装入与 CUDA 匹配的 CuPy，以及 NumPy、SciPy。源代码可直接运行，也可打包为单文件，再由已有 Colab SSH 会话后台启动。后台阶段由手册中的 `--out` 路径记录。每个方法的收据、材料和复波原子写入，同名已封存臂可以跳过。 `nvidia-smi` 的总显存和进程占用与实测账本一起保存。

```bash
refine=research/port_maxwell_gpu_fresnel_20261207/refine
python "$refine/operator_t4_study.py" --tier core --out operator_core_fp64
python "$refine/operator_t4_study.py" --tier full --out operator_full_fp64
python "$refine/build_t4_bundle.py" fresnel fresnel_worker.py
python "$refine/fresnel_t4_campaign.py" fresnel_worker.py --output fresnel_fp64_sealed \
  --budget 210 --solver jacobi_recycle --dbim-plain
```

`core` 比较两个强散射材料，均有 81 个源。`full` 扩到两种几何、两个网格和峰值介电常数 5、8，再加一个更大电尺寸。`isolated` 把相同参考选型、是否修复周期代理和是否回收做配对。固定材料 CIE 更新与 Krylov 都求物理状态，完整 CIE-I 是另一条材料迭代路线。作者 MacroMax 的原谱算子与共同 VIE 分别验证。 [算子推导](THEORY_ZH.md)

## 封存后回到评分端

```bash
python "$refine/score_t4_release.py" --sealed "$casework/fresnel_fp64_sealed" \
  --online "$casework/online" --vault "$casework/scorer" \
  --out "$casework/scored" --include-plain
```

五组评分文件按照全部复数通道的能量聚合。每件目标有相同色标的三个正交切面，以及公开名义体积的 IoU。保留每个频点的复数误差与实际计费表。标准误差和校准候选可在 [TwoSpheres 审计](evidence/twospheres_audit.json) 中查看。

加入合法低频续推时使用 `--include-continuation`。完成 [48³ 读出](fresnel_fine_readout.py) 后再加 `--readout "$casework/fresnel_verified_readout"`。评分入口先检查所选阵列、标定与封存回执，再访问评分目录。细网格复算只覆盖 7.50、7.75 和 8.00 GHz 的 TP，材料沿用原来封存的 $24^3$ 体素。
