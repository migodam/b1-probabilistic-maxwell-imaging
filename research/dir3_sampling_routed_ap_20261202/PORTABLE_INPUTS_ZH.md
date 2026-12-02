# 从公开档案重建方向 3 的输入

`reproduction/` 可重建本轮 215 条观测，无需访问 Inv_SLAM 原工作区的上游目录。它包含 193 条合成训练记录及各自的离线真值与留出、22 套 Fresnel 掩码和空场拟合入射算子、5 套共用接收与原频 Green 算子。Fresnel 的训练和留出复场由读者从原作者文件重建。数据包未压缩大小为 393,568,764 字节，约 375.3 MiB，其中合成部分约 280.5 MiB，实测模板约 94.6 MiB。

## 取得五个 `.exp` 文件

- 从 IOP 的 2001 补充数据页下载 `dielTM_dec8f.exp` 与 `twodielTM_8f.exp`。两者均使用 2 GHz 的记录。 [IOP 2001 补充数据](https://iopscience.iop.org/article/10.1088/0266-5611/17/6/301/data)
- 从 IOP 的 2005 补充数据页下载并解压 `supp.zip`，保留 `FoamDielExtTM.exp`、`FoamDielIntTM.exp` 和 `FoamTwinDielTM.exp`。三者均使用 6 GHz 和 8 GHz 的记录。 [IOP 2005 补充数据](https://iopscience.iop.org/article/10.1088/0266-5611/21/6/S09/data) · [IOP 备用补充数据页](https://beta.iopscience.iop.org/article/10.1088/0266-5611/21/6/S09/data)

这两套数据来自 Institut Fresnel 的暗室基准，研究使用与来源说明见原作者页面。五个文件可置于同一目录或其子目录，每个文件名应只出现一次。 [Institut Fresnel 数据库](https://www.fresnel.fr/3Ddatabase/)

## 重建与使用

从含 `data.py` 和 `portable_inputs.py` 的本轮源码目录运行，Python 环境安装 NumPy、SciPy 和 threadpoolctl。传给 `--bundle` 的是包含 `portable_config.json` 的解包目录，传给 `--raw-dir` 的是自己下载的五个 `.exp` 文件所在目录。

```sh
python portable_inputs.py restore \
  --bundle reproduction --raw-dir ./fresnel_original --output ./data_reproduced
```

重建按文件名和 GHz 频率取原行，以 1 起始的发射和接收编号对齐。散射复场取总场减空场的复共轭，再按已封存的拟合、仅未见发射、仅未见接收和双留出掩码放入各自数组。原六条 2005 配置的 15% 工作半径由重建的合法训练范数重算。入射和接收算子从模板原样取回，实际训练轴裁去没有合法读数的行列。`reproduction/PORTABLE_AUDIT.json` 记录用本地原始归档验证的结果，22 条训练与评分记录的全部数组均逐位相同。

```sh
python run_campaign.py --data-root ./data_reproduced \
  --manifest ./data_reproduced/manifest.json --out ./results/reproduced
python score_campaign.py --data-root ./data_reproduced \
  --manifest ./data_reproduced/manifest.json --sealed ./results/reproduced \
  --out ./results/reproduced_scored
```

重建输出含有 Fresnel 原作者复场值，应继续保存在运行者的本地目录。发布使用 `reproduction/` 中的合成数据和实测模板。公开模板没有 `.exp` 原文件、散射 `Y`、空场测量原值或由训练数据算出的工作半径。
