# Track 3 便携资产打包

从 Inv_SLAM 根目录调用。程序把 ZIP 写到本轮目录。训练和评分资源分别存放，解压目标为 Track 3 目录。源码依赖包按 Inv_SLAM 根目录布局展开，所含文件从已验证的 Git 提交对象读取。

```sh
task=.artifacts/carve_isp_20261201/track3_flow_topological_carving
py=Gaussian/.venv_nn/bin/python

# 历史合成资产和源码依赖的本地配包验证。
"$py" -B "$task/package_track3_release.py" \
  --out "$task/verification/package_smoke" \
  --source-git "$task/publication/worktree"

# 正式合成资产，含冻结确认所用新对象。
"$py" -B "$task/package_track3_release.py" \
  --out "$task/publication" \
  --include-fresh-after-seal "$task/results" \
  --source-git "$task/publication/worktree"
```

- `carve-track3-synthetic-inputs.zip` 的历史部分含 `inputs/public/tap_stage1`、`tap_supplement`、`part1` 和 `large` 的全部登记合成训练数据。共享观测别名和算子仍由清单索引。正式版另含 `inputs/fresh20/online`。
- `carve-track3-synthetic-references.zip` 含 `inputs/reference_bundle` 的历史合成粗网真值和已有独立端口，另保留 6λ 首件的 64²、96² 两个指定评分视图。正式版加入新对象的同格式评分参考，并列出计划和可取得的对象 ID。正式原采集的熵、训练清场和失败收据仍由本地独立原始账本保管。
- `carve-track3-source-dependencies.zip` 为可选源码包。内含 TAP、Track A、Part 1 和 Fresnel 复建适配源码。固定提交和目标目录写在 `TRACK3_SOURCE_PINS.json`。本轮代码、报告与作业输出走各自的交付路径。

两份数据包的清单只引用合成训练和合成评分文件。Fresnel 测量及仅供其使用的算子不进入这两份归档。读者按原作者来源取得 2001/2005 的 `.exp`，用固定标定及掩码复建。 [Fresnel 2001 作者说明](https://www.fresnel.fr/perso/belkebir/Articles/Ip01Introduction_Belkebir.pdf) · [Fresnel 2005 附加采集](https://beta.iopscience.iop.org/article/10.1088/0266-5611/21/6/S09/data)

```sh
"$py" -B "$task/rebuild_fresnel_track3.py" \
  --raw-2001 /path/to/fresnel/2001 \
  --raw-2005 /path/to/fresnel/2005 \
  --work "$task/verification/fresnel_rebuild"
```

正式新材料只在五个确认面板均具备匹配预登记对象、方法、频率日程和预算的 `ONLINE_SEAL.json` 时进入打包。程序验证既有封存记录，随后读取独立评分参考。封存的失败条件保留原分母。
