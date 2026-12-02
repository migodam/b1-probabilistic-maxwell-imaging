# 冻结合同下的逐队列表

材料高质量同时要求全图 L2 ≤ 0.5、内部 L2 ≤ 0.5、IoU ≥ 0.7 且结果非空气。组内比较按当时已付并通过原频资格检查的目标选点。Part 1 和历史队列先按独立材料对配对条件等权平均，再计算材料统计。Austria 六条件和 Fresnel 各观测的中位数为描述统计。配对置信区间统一按独立材料或实物重抽样。

## 独立固定材料电流回放

每行采用相对于精确受限最小值的目标差门 (10^{-6})。配对的计时包含建基、建因子和在线目标检查。稠密参考解在计时区间外计算。空白表示 300 步内未达门。

|材料|空间|更新|达门步|达门墙钟 s|末端相对目标差|稀疏 LU|
|---|---|---|---:|---:|---:|---:|
|4lambda_cavity_48|hard|ambient_wood|—|—|4.31e-03|1|
|4lambda_cavity_48|hard|augmentation_fd|11|0.1643|7.60e-10|1|
|4lambda_cavity_48|hard|native|87|0.1545|8.82e-10|0|
|4lambda_cavity_48|hard|restricted_fd_fresh|4|0.1881|1.77e-10|1|
|4lambda_cavity_48|hard|restricted_fft_fresh|1|0.1127|0.00e+00|0|
|4lambda_cavity_48|soft|ambient_wood|—|—|1.85e-03|1|
|4lambda_cavity_48|soft|augmentation_fd|13|0.1963|6.77e-10|1|
|4lambda_cavity_48|soft|native|77|0.1823|9.21e-10|0|
|4lambda_cavity_48|soft|restricted_fd_fresh|4|0.1733|3.38e-11|1|
|4lambda_cavity_48|soft|restricted_fft_fresh|1|0.0980|0.00e+00|0|
|6lambda_multiple_rings_60|hard|ambient_wood|—|—|4.18e-03|1|
|6lambda_multiple_rings_60|hard|augmentation_fd|17|0.3443|2.95e-10|1|
|6lambda_multiple_rings_60|hard|native|101|0.3073|8.99e-10|0|
|6lambda_multiple_rings_60|hard|restricted_fd_fresh|5|0.3094|7.07e-11|1|
|6lambda_multiple_rings_60|hard|restricted_fft_fresh|1|0.1880|0.00e+00|0|
|6lambda_multiple_rings_60|soft|ambient_wood|—|—|3.94e-03|1|
|6lambda_multiple_rings_60|soft|augmentation_fd|17|0.4300|4.88e-10|1|
|6lambda_multiple_rings_60|soft|native|112|0.3438|9.89e-10|0|
|6lambda_multiple_rings_60|soft|restricted_fd_fresh|5|0.3404|1.19e-10|1|
|6lambda_multiple_rings_60|soft|restricted_fft_fresh|1|0.1882|0.00e+00|0|
|austria_eps4_400MHz|hard|ambient_wood|—|—|4.79e-03|1|
|austria_eps4_400MHz|hard|augmentation_fd|17|0.0730|8.31e-11|1|
|austria_eps4_400MHz|hard|native|100|0.1319|7.23e-10|0|
|austria_eps4_400MHz|hard|restricted_fd_fresh|4|0.0528|4.06e-10|1|
|austria_eps4_400MHz|hard|restricted_fft_fresh|1|0.0326|3.46e-16|0|
|austria_eps4_400MHz|soft|ambient_wood|—|—|3.18e-03|1|
|austria_eps4_400MHz|soft|augmentation_fd|17|0.0714|3.78e-10|1|
|austria_eps4_400MHz|soft|native|119|0.1564|9.96e-10|0|
|austria_eps4_400MHz|soft|restricted_fd_fresh|4|0.0618|4.89e-10|1|
|austria_eps4_400MHz|soft|restricted_fft_fresh|1|0.0451|0.00e+00|0|
|austria_eps7_400MHz|hard|ambient_wood|—|—|9.92e-03|1|
|austria_eps7_400MHz|hard|augmentation_fd|13|0.0766|8.37e-10|1|
|austria_eps7_400MHz|hard|native|99|0.1482|9.08e-10|0|
|austria_eps7_400MHz|hard|restricted_fd_fresh|4|0.0890|3.83e-10|1|
|austria_eps7_400MHz|hard|restricted_fft_fresh|1|0.0392|0.00e+00|0|
|austria_eps7_400MHz|soft|ambient_wood|—|—|7.27e-03|1|
|austria_eps7_400MHz|soft|augmentation_fd|17|0.1335|5.46e-11|1|
|austria_eps7_400MHz|soft|native|117|0.1801|6.79e-10|0|
|austria_eps7_400MHz|soft|restricted_fd_fresh|4|0.0707|7.55e-12|1|
|austria_eps7_400MHz|soft|restricted_fft_fresh|1|0.0368|0.00e+00|0|

## Austria 六条件

### 固定日程 · 全日程已付选点

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|6/6|1|0.698|0.671|0.416|0.467|0.546|1|0|0|0.553|—|—|10.00|
|p_hard|6/6|1|0.751|0.734|0.447|0.493|0.501|0|0|0|0.524|—|—|11.52|
|fft_hard|6/6|1|0.802|0.878|0.508|0.628|0.502|0|0|0|0.621|—|—|11.74|
|soft|6/6|1|0.698|0.663|0.423|0.457|0.490|1|0|0|0.531|—|—|10.53|
|p_soft|6/6|1|0.724|0.670|0.412|0.492|0.556|1|0|0|0.555|—|—|11.98|
|fft_soft|6/6|1|0.723|0.665|0.417|0.496|0.555|1|0|0|0.551|—|—|12.15|
|nie_native|6/6|1|0.706|0.684|0.429|0.440|0.546|1|0|0|0.518|—|—|8.51|
|som|6/6|1|0.945|0.935|0.925|0.128|0.093|0|0|0|0.578|—|—|7.37|
|dbim|6/6|1|0.981|0.996|0.967|0.136|0.051|0|0|0|0.633|—|—|19.33|

### 固定日程 · 共同实付墙钟

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|6/6|1|0.703|0.676|0.427|0.470|0.538|0|0|0|0.584|—|—|10.00|
|p_hard|6/6|1|0.761|0.742|0.457|0.539|0.421|0|0|0|0.660|—|—|11.52|
|fft_hard|6/6|1|0.815|0.898|0.514|0.623|0.470|0|0|0|0.691|—|—|11.74|
|soft|6/6|1|0.702|0.670|0.423|0.457|0.490|1|0|0|0.553|—|—|10.53|
|p_soft|6/6|1|0.724|0.702|0.425|0.526|0.496|0|0|0|0.714|—|—|11.98|
|fft_soft|6/6|1|0.725|0.696|0.435|0.499|0.524|0|0|0|0.703|—|—|12.15|

### 固定日程 · 共同更新数

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|6/6|1|0.698|0.671|0.416|0.467|0.546|1|0|0|0.553|—|—|10.00|
|p_hard|6/6|1|0.751|0.734|0.447|0.493|0.501|0|0|0|0.524|—|—|11.52|
|fft_hard|6/6|1|0.802|0.878|0.508|0.628|0.502|0|0|0|0.621|—|—|11.74|
|soft|6/6|1|0.698|0.663|0.423|0.457|0.490|1|0|0|0.531|—|—|10.53|
|p_soft|6/6|1|0.724|0.670|0.412|0.492|0.556|1|0|0|0.555|—|—|11.98|
|fft_soft|6/6|1|0.723|0.665|0.417|0.496|0.555|1|0|0|0.551|—|—|12.15|

### 固定日程 · 独立材料配对 95% CI

|对照|分组|指标|独立材料|均值差|95% CI|
|---|---|---|---:|---:|---:|
|p_hard:dbim|austria|int_l2|1|-0.485|—|
|p_hard:dbim|austria|iou|1|0.395|—|
|p_hard:dbim|austria|rel_l2|1|-0.251|—|
|p_hard:fft_hard|austria|int_l2|1|-0.104|—|
|p_hard:fft_hard|austria|iou|1|-0.013|—|
|p_hard:fft_hard|austria|rel_l2|1|-0.156|—|
|p_hard:fft_hard|austria|int_l2|1|-0.117|—|
|p_hard:fft_hard|austria|iou|1|-0.008|—|
|p_hard:fft_hard|austria|rel_l2|1|-0.149|—|
|p_hard:hard|austria|int_l2|1|0.050|—|
|p_hard:hard|austria|iou|1|-0.086|—|
|p_hard:hard|austria|rel_l2|1|0.065|—|
|p_hard:hard|austria|int_l2|1|0.055|—|
|p_hard:hard|austria|iou|1|-0.074|—|
|p_hard:hard|austria|rel_l2|1|0.071|—|
|p_soft:dbim|austria|int_l2|1|-0.542|—|
|p_soft:dbim|austria|iou|1|0.463|—|
|p_soft:dbim|austria|rel_l2|1|-0.314|—|
|p_soft:fft_soft|austria|int_l2|1|-0.004|—|
|p_soft:fft_soft|austria|iou|1|-0.005|—|
|p_soft:fft_soft|austria|rel_l2|1|0.006|—|
|p_soft:fft_soft|austria|int_l2|1|-0.002|—|
|p_soft:fft_soft|austria|iou|1|-0.003|—|
|p_soft:fft_soft|austria|rel_l2|1|0.005|—|
|p_soft:soft|austria|int_l2|1|0.000|—|
|p_soft:soft|austria|iou|1|-0.005|—|
|p_soft:soft|austria|rel_l2|1|0.032|—|
|p_soft:soft|austria|int_l2|1|-0.004|—|
|p_soft:soft|austria|iou|1|0.003|—|
|p_soft:soft|austria|rel_l2|1|0.031|—|

### 实际开方门 · 全日程已付选点

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|6/6|1|0.697|0.670|0.416|0.467|0.546|1|0|0|0.556|—|—|10.32|
|p_hard|6/6|1|0.766|0.750|0.455|0.507|0.468|0|0|0|0.525|—|—|6.83|
|fft_hard|6/6|1|0.825|0.891|0.522|0.632|0.444|0|0|0|0.622|—|—|7.07|
|soft|6/6|1|0.698|0.663|0.423|0.457|0.490|1|0|0|0.532|—|—|10.03|
|p_soft|6/6|1|0.732|0.687|0.420|0.505|0.528|1|0|0|0.608|—|—|7.02|
|fft_soft|6/6|1|0.732|0.702|0.448|0.505|0.486|1|0|0|0.588|—|—|6.98|
|nie_native|6/6|1|0.706|0.680|0.429|0.440|0.546|1|0|0|0.536|—|—|8.55|

### 实际开方门 · 独立材料配对 95% CI

|对照|分组|指标|独立材料|均值差|95% CI|
|---|---|---|---:|---:|---:|
|p_hard:fft_hard|austria|int_l2|1|-0.085|—|
|p_hard:fft_hard|austria|iou|1|0.012|—|
|p_hard:fft_hard|austria|rel_l2|1|-0.141|—|
|p_hard:hard|austria|int_l2|1|0.062|—|
|p_hard:hard|austria|iou|1|-0.099|—|
|p_hard:hard|austria|rel_l2|1|0.080|—|
|p_soft:fft_soft|austria|int_l2|1|-0.017|—|
|p_soft:fft_soft|austria|iou|1|0.012|—|
|p_soft:fft_soft|austria|rel_l2|1|-0.015|—|
|p_soft:soft|austria|int_l2|1|-0.006|—|
|p_soft:soft|austria|iou|1|-0.006|—|
|p_soft:soft|austria|rel_l2|1|0.024|—|

## R13/R14/SRAP 历史队列

### 固定日程 · 全日程已付选点

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|120/120|96|0.728|0.915|0.499|0.505|0.498|37|20|0|0.334|—|—|3.72|
|p_hard|120/120|96|0.933|1.038|0.565|0.705|0.442|33|19|0|0.306|—|—|4.38|
|fft_hard|120/120|96|0.912|1.041|0.568|0.699|0.478|34|20|0|0.280|—|—|4.38|
|soft|120/120|96|0.529|0.595|0.420|0.288|0.568|40|24|0|0.275|—|—|3.77|
|p_soft|120/120|96|0.428|0.585|0.362|0.233|0.616|37|22|1|0.225|—|—|4.50|
|fft_soft|120/120|96|0.411|0.567|0.353|0.213|0.635|40|26|1|0.225|—|—|4.44|
|nie_native|120/120|96|0.810|0.961|0.521|0.582|0.508|39|22|0|0.260|—|—|2.49|
|som|120/120|96|0.957|0.841|0.932|0.198|0.178|13|10|2|0.563|—|—|3.04|
|dbim|120/120|96|0.976|0.918|0.966|0.190|0.107|9|9|2|0.610|—|—|5.38|

### 固定日程 · 共同实付墙钟

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|120/120|96|0.729|0.917|0.499|0.505|0.494|34|19|0|0.395|—|—|3.72|
|p_hard|120/120|96|0.929|1.045|0.538|0.702|0.439|29|16|0|0.429|—|—|4.38|
|fft_hard|120/120|96|0.921|1.055|0.554|0.708|0.466|32|18|0|0.345|—|—|4.38|
|soft|120/120|96|0.549|0.612|0.430|0.293|0.563|38|22|0|0.295|—|—|3.77|
|p_soft|120/120|96|0.496|0.632|0.402|0.271|0.577|29|17|1|0.299|—|—|4.50|
|fft_soft|120/120|96|0.463|0.615|0.384|0.243|0.608|34|22|1|0.264|—|—|4.44|

### 固定日程 · 共同更新数

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|120/120|96|0.728|0.915|0.499|0.505|0.498|37|20|0|0.334|—|—|3.72|
|p_hard|120/120|96|0.933|1.038|0.565|0.705|0.442|33|19|0|0.306|—|—|4.38|
|fft_hard|120/120|96|0.912|1.041|0.568|0.699|0.478|34|20|0|0.280|—|—|4.38|
|soft|120/120|96|0.529|0.595|0.420|0.288|0.568|40|24|0|0.275|—|—|3.77|
|p_soft|120/120|96|0.428|0.585|0.362|0.233|0.616|37|22|1|0.225|—|—|4.50|
|fft_soft|120/120|96|0.411|0.567|0.353|0.213|0.635|40|26|1|0.225|—|—|4.44|

### 固定日程 · 独立材料配对 95% CI

|对照|分组|指标|独立材料|均值差|95% CI|
|---|---|---|---:|---:|---:|
|p_hard:dbim|r13|int_l2|48|-0.236|[-0.305, -0.174]|
|p_hard:dbim|r13|iou|48|0.223|[0.159, 0.290]|
|p_hard:dbim|r13|rel_l2|48|0.277|[0.102, 0.449]|
|p_hard:dbim|r14|int_l2|24|-0.164|[-0.259, -0.069]|
|p_hard:dbim|r14|iou|24|0.116|[0.025, 0.205]|
|p_hard:dbim|r14|rel_l2|24|0.279|[0.049, 0.542]|
|p_hard:dbim|srap|int_l2|24|-0.541|[-0.607, -0.471]|
|p_hard:dbim|srap|iou|24|0.433|[0.345, 0.523]|
|p_hard:dbim|srap|rel_l2|24|-0.304|[-0.473, -0.129]|
|p_hard:fft_hard|r13|int_l2|48|-0.014|[-0.048, 0.017]|
|p_hard:fft_hard|r13|iou|48|-0.020|[-0.043, -0.004]|
|p_hard:fft_hard|r13|rel_l2|48|-0.014|[-0.091, 0.080]|
|p_hard:fft_hard|r14|int_l2|24|0.016|[-0.009, 0.044]|
|p_hard:fft_hard|r14|iou|24|-0.017|[-0.027, -0.008]|
|p_hard:fft_hard|r14|rel_l2|24|0.027|[0.001, 0.055]|
|p_hard:fft_hard|srap|int_l2|24|0.008|[-0.007, 0.024]|
|p_hard:fft_hard|srap|iou|24|-0.019|[-0.042, -0.001]|
|p_hard:fft_hard|srap|rel_l2|24|-0.040|[-0.128, 0.030]|
|p_hard:fft_hard|r13|int_l2|48|-0.016|[-0.051, 0.015]|
|p_hard:fft_hard|r13|iou|48|-0.022|[-0.045, -0.005]|
|p_hard:fft_hard|r13|rel_l2|48|-0.017|[-0.096, 0.078]|
|p_hard:fft_hard|r14|int_l2|24|0.017|[-0.012, 0.046]|
|p_hard:fft_hard|r14|iou|24|-0.017|[-0.028, -0.008]|
|p_hard:fft_hard|r14|rel_l2|24|0.030|[0.000, 0.061]|
|p_hard:fft_hard|srap|int_l2|24|0.007|[-0.002, 0.018]|
|p_hard:fft_hard|srap|iou|24|-0.011|[-0.027, 0.001]|
|p_hard:fft_hard|srap|rel_l2|24|-0.031|[-0.097, 0.010]|
|p_hard:hard|r13|int_l2|48|0.014|[-0.071, 0.076]|
|p_hard:hard|r13|iou|48|-0.020|[-0.045, 0.004]|
|p_hard:hard|r13|rel_l2|48|0.119|[-0.010, 0.239]|
|p_hard:hard|r14|int_l2|24|0.017|[-0.061, 0.099]|
|p_hard:hard|r14|iou|24|-0.024|[-0.058, 0.000]|
|p_hard:hard|r14|rel_l2|24|0.104|[-0.016, 0.267]|
|p_hard:hard|srap|int_l2|24|0.049|[0.014, 0.086]|
|p_hard:hard|srap|iou|24|-0.077|[-0.137, -0.026]|
|p_hard:hard|srap|rel_l2|24|0.171|[0.055, 0.314]|
|p_hard:hard|r13|int_l2|48|0.015|[-0.068, 0.078]|
|p_hard:hard|r13|iou|48|-0.020|[-0.045, 0.004]|
|p_hard:hard|r13|rel_l2|48|0.120|[-0.004, 0.241]|
|p_hard:hard|r14|int_l2|24|0.016|[-0.060, 0.100]|
|p_hard:hard|r14|iou|24|-0.023|[-0.058, 0.001]|
|p_hard:hard|r14|rel_l2|24|0.101|[-0.021, 0.267]|
|p_hard:hard|srap|int_l2|24|0.052|[0.017, 0.091]|
|p_hard:hard|srap|iou|24|-0.082|[-0.135, -0.036]|
|p_hard:hard|srap|rel_l2|24|0.183|[0.060, 0.334]|
|p_soft:dbim|r13|int_l2|48|-0.365|[-0.453, -0.268]|
|p_soft:dbim|r13|iou|48|0.358|[0.297, 0.419]|
|p_soft:dbim|r13|rel_l2|48|-0.262|[-0.375, -0.136]|
|p_soft:dbim|r14|int_l2|24|-0.282|[-0.383, -0.181]|
|p_soft:dbim|r14|iou|24|0.234|[0.148, 0.321]|
|p_soft:dbim|r14|rel_l2|24|-0.214|[-0.322, -0.106]|
|p_soft:dbim|srap|int_l2|24|-0.623|[-0.688, -0.549]|
|p_soft:dbim|srap|iou|24|0.564|[0.471, 0.651]|
|p_soft:dbim|srap|rel_l2|24|-0.526|[-0.679, -0.352]|
|p_soft:fft_soft|r13|int_l2|48|0.037|[-0.022, 0.129]|
|p_soft:fft_soft|r13|iou|48|-0.012|[-0.035, 0.005]|
|p_soft:fft_soft|r13|rel_l2|48|0.042|[-0.054, 0.170]|
|p_soft:fft_soft|r14|int_l2|24|0.009|[-0.009, 0.028]|
|p_soft:fft_soft|r14|iou|24|-0.009|[-0.020, 0.000]|
|p_soft:fft_soft|r14|rel_l2|24|-0.001|[-0.032, 0.028]|
|p_soft:fft_soft|srap|int_l2|24|0.004|[-0.025, 0.026]|
|p_soft:fft_soft|srap|iou|24|-0.018|[-0.049, 0.008]|
|p_soft:fft_soft|srap|rel_l2|24|-0.013|[-0.055, 0.023]|
|p_soft:fft_soft|r13|int_l2|48|0.035|[-0.026, 0.129]|
|p_soft:fft_soft|r13|iou|48|-0.012|[-0.035, 0.008]|
|p_soft:fft_soft|r13|rel_l2|48|0.039|[-0.067, 0.169]|
|p_soft:fft_soft|r14|int_l2|24|0.007|[-0.014, 0.030]|
|p_soft:fft_soft|r14|iou|24|-0.010|[-0.022, 0.001]|
|p_soft:fft_soft|r14|rel_l2|24|-0.004|[-0.039, 0.030]|
|p_soft:fft_soft|srap|int_l2|24|0.005|[-0.004, 0.013]|
|p_soft:fft_soft|srap|iou|24|-0.005|[-0.019, 0.009]|
|p_soft:fft_soft|srap|rel_l2|24|-0.000|[-0.019, 0.015]|
|p_soft:soft|r13|int_l2|48|-0.009|[-0.082, 0.097]|
|p_soft:soft|r13|iou|48|0.007|[-0.036, 0.045]|
|p_soft:soft|r13|rel_l2|48|-0.004|[-0.114, 0.140]|
|p_soft:soft|r14|int_l2|24|-0.029|[-0.059, -0.003]|
|p_soft:soft|r14|iou|24|0.014|[-0.006, 0.037]|
|p_soft:soft|r14|rel_l2|24|-0.059|[-0.123, -0.002]|
|p_soft:soft|srap|int_l2|24|0.063|[0.014, 0.116]|
|p_soft:soft|srap|iou|24|-0.083|[-0.127, -0.043]|
|p_soft:soft|srap|rel_l2|24|0.148|[0.061, 0.250]|
|p_soft:soft|r13|int_l2|48|-0.009|[-0.083, 0.098]|
|p_soft:soft|r13|iou|48|-0.000|[-0.041, 0.032]|
|p_soft:soft|r13|rel_l2|48|-0.006|[-0.115, 0.139]|
|p_soft:soft|r14|int_l2|24|-0.031|[-0.061, -0.005]|
|p_soft:soft|r14|iou|24|0.014|[-0.007, 0.038]|
|p_soft:soft|r14|rel_l2|24|-0.063|[-0.125, -0.007]|
|p_soft:soft|srap|int_l2|24|0.056|[0.021, 0.103]|
|p_soft:soft|srap|iou|24|-0.049|[-0.088, -0.019]|
|p_soft:soft|srap|rel_l2|24|0.130|[0.011, 0.305]|

### 实际开方门 · 全日程已付选点

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|120/120|96|0.735|0.900|0.493|0.488|0.487|34|18|0|0.440|—|—|1.81|
|p_hard|120/120|96|0.924|1.018|0.536|0.655|0.435|34|18|0|0.425|—|—|1.69|
|fft_hard|120/120|96|0.903|0.985|0.515|0.618|0.447|33|17|0|0.439|—|—|1.72|
|soft|120/120|96|0.568|0.609|0.445|0.307|0.536|38|22|0|0.293|—|—|2.03|
|p_soft|120/120|96|0.522|0.603|0.407|0.278|0.580|37|20|1|0.290|—|—|1.60|
|fft_soft|120/120|96|0.492|0.588|0.403|0.272|0.575|39|22|1|0.287|—|—|1.50|
|nie_native|120/120|96|0.788|0.962|0.514|0.581|0.511|35|18|0|0.267|—|—|1.56|

### 实际开方门 · 独立材料配对 95% CI

|对照|分组|指标|独立材料|均值差|95% CI|
|---|---|---|---:|---:|---:|
|p_hard:fft_hard|r13|int_l2|48|-0.004|[-0.032, 0.023]|
|p_hard:fft_hard|r13|iou|48|0.015|[-0.013, 0.049]|
|p_hard:fft_hard|r13|rel_l2|48|0.042|[-0.010, 0.119]|
|p_hard:fft_hard|r14|int_l2|24|0.042|[-0.004, 0.106]|
|p_hard:fft_hard|r14|iou|24|-0.022|[-0.042, -0.006]|
|p_hard:fft_hard|r14|rel_l2|24|0.052|[-0.003, 0.128]|
|p_hard:fft_hard|srap|int_l2|24|0.005|[0.001, 0.008]|
|p_hard:fft_hard|srap|iou|24|0.000|[-0.002, 0.003]|
|p_hard:fft_hard|srap|rel_l2|24|-0.004|[-0.015, 0.004]|
|p_hard:hard|r13|int_l2|48|0.006|[-0.074, 0.067]|
|p_hard:hard|r13|iou|48|0.001|[-0.028, 0.033]|
|p_hard:hard|r13|rel_l2|48|0.127|[0.000, 0.247]|
|p_hard:hard|r14|int_l2|24|0.041|[0.000, 0.104]|
|p_hard:hard|r14|iou|24|-0.031|[-0.070, -0.002]|
|p_hard:hard|r14|rel_l2|24|0.130|[0.038, 0.275]|
|p_hard:hard|srap|int_l2|24|0.024|[0.001, 0.050]|
|p_hard:hard|srap|iou|24|-0.038|[-0.081, -0.010]|
|p_hard:hard|srap|rel_l2|24|0.089|[0.011, 0.208]|
|p_soft:fft_soft|r13|int_l2|48|0.037|[-0.017, 0.125]|
|p_soft:fft_soft|r13|iou|48|-0.008|[-0.030, 0.010]|
|p_soft:fft_soft|r13|rel_l2|48|0.034|[-0.060, 0.161]|
|p_soft:fft_soft|r14|int_l2|24|0.001|[-0.012, 0.014]|
|p_soft:fft_soft|r14|iou|24|-0.000|[-0.011, 0.013]|
|p_soft:fft_soft|r14|rel_l2|24|-0.009|[-0.036, 0.014]|
|p_soft:fft_soft|srap|int_l2|24|0.009|[-0.000, 0.022]|
|p_soft:fft_soft|srap|iou|24|-0.003|[-0.006, -0.001]|
|p_soft:fft_soft|srap|rel_l2|24|0.004|[-0.003, 0.013]|
|p_soft:soft|r13|int_l2|48|0.013|[-0.051, 0.104]|
|p_soft:soft|r13|iou|48|-0.009|[-0.049, 0.028]|
|p_soft:soft|r13|rel_l2|48|0.007|[-0.088, 0.140]|
|p_soft:soft|r14|int_l2|24|-0.030|[-0.057, -0.006]|
|p_soft:soft|r14|iou|24|0.016|[-0.006, 0.039]|
|p_soft:soft|r14|rel_l2|24|-0.062|[-0.117, -0.015]|
|p_soft:soft|srap|int_l2|24|0.029|[0.008, 0.058]|
|p_soft:soft|srap|iou|24|-0.016|[-0.031, -0.003]|
|p_soft:soft|srap|rel_l2|24|0.025|[-0.021, 0.075]|

## Part 1 二十个独立材料

### 固定日程 · 全日程已付选点

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|60/60|20|0.792|0.877|0.739|0.271|0.099|0|0|0|0.629|—|—|18.49|
|p_hard|60/60|20|0.812|0.925|0.735|0.316|0.111|0|0|0|0.630|—|—|20.22|
|fft_hard|60/60|20|0.805|0.920|0.728|0.313|0.119|0|0|0|0.623|—|—|21.11|
|soft|60/60|20|0.808|0.875|0.752|0.249|0.088|0|0|0|0.625|—|—|20.20|
|p_soft|60/60|20|0.806|0.910|0.736|0.291|0.097|0|0|0|0.628|—|—|22.87|
|fft_soft|60/60|20|0.792|0.899|0.733|0.296|0.097|0|0|0|0.624|—|—|22.02|
|nie_native|60/60|20|0.810|0.898|0.727|0.307|0.111|0|0|0|0.610|—|—|17.48|
|som|60/60|20|0.947|0.936|0.942|0.110|0.027|0|0|0|0.526|—|—|8.46|
|dbim|60/60|20|0.964|0.970|0.959|0.119|0.026|0|0|0|0.650|—|—|38.53|

### 固定日程 · 共同实付墙钟

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|60/60|20|0.792|0.877|0.742|0.271|0.099|0|0|0|0.629|—|—|18.49|
|p_hard|60/60|20|0.810|0.916|0.728|0.307|0.102|0|0|0|0.673|—|—|20.22|
|fft_hard|60/60|20|0.802|0.912|0.726|0.297|0.084|0|0|0|0.662|—|—|21.11|
|soft|60/60|20|0.807|0.873|0.751|0.245|0.078|0|0|0|0.629|—|—|20.20|
|p_soft|60/60|20|0.797|0.884|0.729|0.279|0.085|0|0|0|0.683|—|—|22.87|
|fft_soft|60/60|20|0.787|0.894|0.728|0.292|0.079|0|0|0|0.684|—|—|22.02|

### 固定日程 · 共同更新数

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|60/60|20|0.792|0.877|0.739|0.271|0.099|0|0|0|0.629|—|—|18.49|
|p_hard|60/60|20|0.812|0.925|0.735|0.316|0.111|0|0|0|0.630|—|—|20.22|
|fft_hard|60/60|20|0.805|0.920|0.728|0.313|0.119|0|0|0|0.623|—|—|21.11|
|soft|60/60|20|0.808|0.875|0.752|0.249|0.088|0|0|0|0.625|—|—|20.20|
|p_soft|60/60|20|0.806|0.910|0.736|0.291|0.097|0|0|0|0.628|—|—|22.87|
|fft_soft|60/60|20|0.792|0.899|0.733|0.296|0.097|0|0|0|0.624|—|—|22.02|

### 固定日程 · 独立材料配对 95% CI

|对照|分组|指标|独立材料|均值差|95% CI|
|---|---|---|---:|---:|---:|
|p_hard:dbim|p1|int_l2|20|-0.208|[-0.268, -0.125]|
|p_hard:dbim|p1|iou|20|0.121|[0.069, 0.177]|
|p_hard:dbim|p1|rel_l2|20|-0.040|[-0.175, 0.200]|
|p_hard:fft_hard|p1|int_l2|20|0.011|[0.004, 0.018]|
|p_hard:fft_hard|p1|iou|20|-0.005|[-0.014, 0.005]|
|p_hard:fft_hard|p1|rel_l2|20|0.004|[-0.004, 0.013]|
|p_hard:fft_hard|p1|int_l2|20|0.004|[-0.007, 0.013]|
|p_hard:fft_hard|p1|iou|20|-0.008|[-0.019, 0.001]|
|p_hard:fft_hard|p1|rel_l2|20|0.005|[-0.002, 0.014]|
|p_hard:hard|p1|int_l2|20|0.016|[-0.026, 0.084]|
|p_hard:hard|p1|iou|20|0.000|[-0.014, 0.019]|
|p_hard:hard|p1|rel_l2|20|0.039|[0.003, 0.096]|
|p_hard:hard|p1|int_l2|20|0.016|[-0.026, 0.085]|
|p_hard:hard|p1|iou|20|0.002|[-0.012, 0.021]|
|p_hard:hard|p1|rel_l2|20|0.039|[0.003, 0.096]|
|p_soft:dbim|p1|int_l2|20|-0.197|[-0.246, -0.134]|
|p_soft:dbim|p1|iou|20|0.102|[0.056, 0.151]|
|p_soft:dbim|p1|rel_l2|20|-0.056|[-0.189, 0.172]|
|p_soft:fft_soft|p1|int_l2|20|0.004|[-0.005, 0.011]|
|p_soft:fft_soft|p1|iou|20|-0.005|[-0.012, 0.003]|
|p_soft:fft_soft|p1|rel_l2|20|-0.010|[-0.043, 0.009]|
|p_soft:fft_soft|p1|int_l2|20|0.006|[-0.000, 0.012]|
|p_soft:fft_soft|p1|iou|20|-0.008|[-0.015, -0.003]|
|p_soft:fft_soft|p1|rel_l2|20|0.010|[0.000, 0.021]|
|p_soft:soft|p1|int_l2|20|0.015|[-0.016, 0.066]|
|p_soft:soft|p1|iou|20|0.003|[-0.014, 0.018]|
|p_soft:soft|p1|rel_l2|20|0.011|[-0.012, 0.049]|
|p_soft:soft|p1|int_l2|20|0.019|[-0.016, 0.079]|
|p_soft:soft|p1|iou|20|0.000|[-0.013, 0.012]|
|p_soft:soft|p1|rel_l2|20|0.029|[-0.011, 0.103]|

### 实际开方门 · 全日程已付选点

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|60/60|20|0.792|0.876|0.739|0.271|0.099|0|0|0|0.629|—|—|18.42|
|p_hard|60/60|20|0.813|0.909|0.722|0.299|0.123|0|0|0|0.625|—|—|15.12|
|fft_hard|60/60|20|0.798|0.906|0.719|0.292|0.119|0|0|0|0.636|—|—|14.42|
|soft|60/60|20|0.807|0.874|0.752|0.249|0.088|0|0|0|0.625|—|—|20.78|
|p_soft|60/60|20|0.805|0.887|0.743|0.269|0.087|0|0|0|0.628|—|—|16.00|
|fft_soft|60/60|20|0.800|0.844|0.746|0.272|0.087|0|0|0|0.633|—|—|15.39|
|nie_native|60/60|20|0.815|0.901|0.739|0.304|0.111|0|0|1|0.610|—|—|15.14|

### 实际开方门 · 独立材料配对 95% CI

|对照|分组|指标|独立材料|均值差|95% CI|
|---|---|---|---:|---:|---:|
|p_hard:fft_hard|p1|int_l2|20|0.007|[0.001, 0.015]|
|p_hard:fft_hard|p1|iou|20|-0.002|[-0.008, 0.003]|
|p_hard:fft_hard|p1|rel_l2|20|0.004|[-0.008, 0.014]|
|p_hard:hard|p1|int_l2|20|0.014|[-0.025, 0.075]|
|p_hard:hard|p1|iou|20|0.003|[-0.012, 0.021]|
|p_hard:hard|p1|rel_l2|20|0.033|[0.001, 0.078]|
|p_soft:fft_soft|p1|int_l2|20|0.019|[-0.002, 0.055]|
|p_soft:fft_soft|p1|iou|20|-0.003|[-0.011, 0.004]|
|p_soft:fft_soft|p1|rel_l2|20|0.042|[-0.002, 0.125]|
|p_soft:soft|p1|int_l2|20|0.017|[-0.009, 0.059]|
|p_soft:soft|p1|iou|20|-0.006|[-0.019, 0.005]|
|p_soft:soft|p1|rel_l2|20|0.012|[-0.010, 0.048]|

## Institut Fresnel 实测

### 固定日程 · 全日程已付选点

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|22/22|5|—|—|—|—|—|0|—|4|0.280|0.790|0.914|48.46|
|p_hard|22/22|5|—|—|—|—|—|0|—|4|0.279|0.772|0.915|55.30|
|fft_hard|22/22|5|—|—|—|—|—|0|—|4|0.279|0.772|0.915|58.63|
|soft|22/22|5|—|—|—|—|—|0|—|0|0.154|0.393|0.543|60.09|
|p_soft|22/22|5|—|—|—|—|—|0|—|0|0.154|0.390|0.543|63.08|
|fft_soft|22/22|5|—|—|—|—|—|0|—|0|0.154|0.390|0.543|60.89|
|nie_native|22/22|5|—|—|—|—|—|0|—|4|0.416|0.894|0.929|56.52|
|som|22/22|5|—|—|—|—|—|0|—|0|0.406|0.810|0.641|32.08|
|dbim|22/22|5|—|—|—|—|—|0|—|0|0.139|0.789|0.520|34.58|

### 固定日程 · 共同实付墙钟

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|22/22|5|—|—|—|—|—|0|—|4|0.317|0.790|0.920|48.46|
|p_hard|22/22|5|—|—|—|—|—|0|—|4|0.363|0.833|0.923|55.30|
|fft_hard|22/22|5|—|—|—|—|—|0|—|4|0.363|0.890|0.922|58.63|
|soft|22/22|5|—|—|—|—|—|0|—|0|0.305|0.727|0.651|60.09|
|p_soft|22/22|5|—|—|—|—|—|0|—|0|0.259|0.676|0.622|63.08|
|fft_soft|22/22|5|—|—|—|—|—|0|—|0|0.239|0.676|0.547|60.89|

### 固定日程 · 共同更新数

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|22/22|5|—|—|—|—|—|0|—|4|0.286|0.790|0.914|48.46|
|p_hard|22/22|5|—|—|—|—|—|0|—|4|0.283|0.772|0.915|55.30|
|fft_hard|22/22|5|—|—|—|—|—|0|—|4|0.283|0.772|0.915|58.63|
|soft|22/22|5|—|—|—|—|—|0|—|0|0.154|0.393|0.543|60.09|
|p_soft|22/22|5|—|—|—|—|—|0|—|0|0.154|0.390|0.543|63.08|
|fft_soft|22/22|5|—|—|—|—|—|0|—|0|0.154|0.390|0.543|60.89|

### 固定日程 · 独立材料配对 95% CI

|对照|分组|指标|独立材料|均值差|95% CI|
|---|---|---|---:|---:|---:|
|p_hard:dbim|2001_balanced|int_l2|0|—|—|
|p_hard:dbim|2001_balanced|iou|0|—|—|
|p_hard:dbim|2001_balanced|rel_l2|0|—|—|
|p_hard:dbim|2005_balanced|int_l2|0|—|—|
|p_hard:dbim|2005_balanced|iou|0|—|—|
|p_hard:dbim|2005_balanced|rel_l2|0|—|—|
|p_hard:dbim|2005_original|int_l2|0|—|—|
|p_hard:dbim|2005_original|iou|0|—|—|
|p_hard:dbim|2005_original|rel_l2|0|—|—|
|p_hard:dbim|fresnel|int_l2|0|—|—|
|p_hard:dbim|fresnel|iou|0|—|—|
|p_hard:dbim|fresnel|rel_l2|0|—|—|
|p_hard:fft_hard|2001_balanced|int_l2|0|—|—|
|p_hard:fft_hard|2001_balanced|iou|0|—|—|
|p_hard:fft_hard|2001_balanced|rel_l2|0|—|—|
|p_hard:fft_hard|2005_balanced|int_l2|0|—|—|
|p_hard:fft_hard|2005_balanced|iou|0|—|—|
|p_hard:fft_hard|2005_balanced|rel_l2|0|—|—|
|p_hard:fft_hard|2005_original|int_l2|0|—|—|
|p_hard:fft_hard|2005_original|iou|0|—|—|
|p_hard:fft_hard|2005_original|rel_l2|0|—|—|
|p_hard:fft_hard|fresnel|int_l2|0|—|—|
|p_hard:fft_hard|fresnel|iou|0|—|—|
|p_hard:fft_hard|fresnel|rel_l2|0|—|—|
|p_hard:fft_hard|2001_balanced|int_l2|0|—|—|
|p_hard:fft_hard|2001_balanced|iou|0|—|—|
|p_hard:fft_hard|2001_balanced|rel_l2|0|—|—|
|p_hard:fft_hard|2005_balanced|int_l2|0|—|—|
|p_hard:fft_hard|2005_balanced|iou|0|—|—|
|p_hard:fft_hard|2005_balanced|rel_l2|0|—|—|
|p_hard:fft_hard|2005_original|int_l2|0|—|—|
|p_hard:fft_hard|2005_original|iou|0|—|—|
|p_hard:fft_hard|2005_original|rel_l2|0|—|—|
|p_hard:fft_hard|fresnel|int_l2|0|—|—|
|p_hard:fft_hard|fresnel|iou|0|—|—|
|p_hard:fft_hard|fresnel|rel_l2|0|—|—|
|p_hard:hard|2001_balanced|int_l2|0|—|—|
|p_hard:hard|2001_balanced|iou|0|—|—|
|p_hard:hard|2001_balanced|rel_l2|0|—|—|
|p_hard:hard|2005_balanced|int_l2|0|—|—|
|p_hard:hard|2005_balanced|iou|0|—|—|
|p_hard:hard|2005_balanced|rel_l2|0|—|—|
|p_hard:hard|2005_original|int_l2|0|—|—|
|p_hard:hard|2005_original|iou|0|—|—|
|p_hard:hard|2005_original|rel_l2|0|—|—|
|p_hard:hard|fresnel|int_l2|0|—|—|
|p_hard:hard|fresnel|iou|0|—|—|
|p_hard:hard|fresnel|rel_l2|0|—|—|
|p_hard:hard|2001_balanced|int_l2|0|—|—|
|p_hard:hard|2001_balanced|iou|0|—|—|
|p_hard:hard|2001_balanced|rel_l2|0|—|—|
|p_hard:hard|2005_balanced|int_l2|0|—|—|
|p_hard:hard|2005_balanced|iou|0|—|—|
|p_hard:hard|2005_balanced|rel_l2|0|—|—|
|p_hard:hard|2005_original|int_l2|0|—|—|
|p_hard:hard|2005_original|iou|0|—|—|
|p_hard:hard|2005_original|rel_l2|0|—|—|
|p_hard:hard|fresnel|int_l2|0|—|—|
|p_hard:hard|fresnel|iou|0|—|—|
|p_hard:hard|fresnel|rel_l2|0|—|—|
|p_soft:dbim|2001_balanced|int_l2|0|—|—|
|p_soft:dbim|2001_balanced|iou|0|—|—|
|p_soft:dbim|2001_balanced|rel_l2|0|—|—|
|p_soft:dbim|2005_balanced|int_l2|0|—|—|
|p_soft:dbim|2005_balanced|iou|0|—|—|
|p_soft:dbim|2005_balanced|rel_l2|0|—|—|
|p_soft:dbim|2005_original|int_l2|0|—|—|
|p_soft:dbim|2005_original|iou|0|—|—|
|p_soft:dbim|2005_original|rel_l2|0|—|—|
|p_soft:dbim|fresnel|int_l2|0|—|—|
|p_soft:dbim|fresnel|iou|0|—|—|
|p_soft:dbim|fresnel|rel_l2|0|—|—|
|p_soft:fft_soft|2001_balanced|int_l2|0|—|—|
|p_soft:fft_soft|2001_balanced|iou|0|—|—|
|p_soft:fft_soft|2001_balanced|rel_l2|0|—|—|
|p_soft:fft_soft|2005_balanced|int_l2|0|—|—|
|p_soft:fft_soft|2005_balanced|iou|0|—|—|
|p_soft:fft_soft|2005_balanced|rel_l2|0|—|—|
|p_soft:fft_soft|2005_original|int_l2|0|—|—|
|p_soft:fft_soft|2005_original|iou|0|—|—|
|p_soft:fft_soft|2005_original|rel_l2|0|—|—|
|p_soft:fft_soft|fresnel|int_l2|0|—|—|
|p_soft:fft_soft|fresnel|iou|0|—|—|
|p_soft:fft_soft|fresnel|rel_l2|0|—|—|
|p_soft:fft_soft|2001_balanced|int_l2|0|—|—|
|p_soft:fft_soft|2001_balanced|iou|0|—|—|
|p_soft:fft_soft|2001_balanced|rel_l2|0|—|—|
|p_soft:fft_soft|2005_balanced|int_l2|0|—|—|
|p_soft:fft_soft|2005_balanced|iou|0|—|—|
|p_soft:fft_soft|2005_balanced|rel_l2|0|—|—|
|p_soft:fft_soft|2005_original|int_l2|0|—|—|
|p_soft:fft_soft|2005_original|iou|0|—|—|
|p_soft:fft_soft|2005_original|rel_l2|0|—|—|
|p_soft:fft_soft|fresnel|int_l2|0|—|—|
|p_soft:fft_soft|fresnel|iou|0|—|—|
|p_soft:fft_soft|fresnel|rel_l2|0|—|—|
|p_soft:soft|2001_balanced|int_l2|0|—|—|
|p_soft:soft|2001_balanced|iou|0|—|—|
|p_soft:soft|2001_balanced|rel_l2|0|—|—|
|p_soft:soft|2005_balanced|int_l2|0|—|—|
|p_soft:soft|2005_balanced|iou|0|—|—|
|p_soft:soft|2005_balanced|rel_l2|0|—|—|
|p_soft:soft|2005_original|int_l2|0|—|—|
|p_soft:soft|2005_original|iou|0|—|—|
|p_soft:soft|2005_original|rel_l2|0|—|—|
|p_soft:soft|fresnel|int_l2|0|—|—|
|p_soft:soft|fresnel|iou|0|—|—|
|p_soft:soft|fresnel|rel_l2|0|—|—|
|p_soft:soft|2001_balanced|int_l2|0|—|—|
|p_soft:soft|2001_balanced|iou|0|—|—|
|p_soft:soft|2001_balanced|rel_l2|0|—|—|
|p_soft:soft|2005_balanced|int_l2|0|—|—|
|p_soft:soft|2005_balanced|iou|0|—|—|
|p_soft:soft|2005_balanced|rel_l2|0|—|—|
|p_soft:soft|2005_original|int_l2|0|—|—|
|p_soft:soft|2005_original|iou|0|—|—|
|p_soft:soft|2005_original|rel_l2|0|—|—|
|p_soft:soft|fresnel|int_l2|0|—|—|
|p_soft:soft|fresnel|iou|0|—|—|
|p_soft:soft|fresnel|rel_l2|0|—|—|

### 实际开方门 · 全日程已付选点

|方法|合格观测/槽|合格物体|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量观测|全条件高质量物体|空气观测|训练复场中位|留源中位|留收中位|实际墙钟中位 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hard|22/22|5|—|—|—|—|—|0|—|4|0.284|0.803|0.921|31.44|
|p_hard|22/22|5|—|—|—|—|—|0|—|4|0.280|0.787|0.914|31.75|
|fft_hard|22/22|5|—|—|—|—|—|0|—|4|0.280|0.787|0.914|34.61|
|soft|22/22|5|—|—|—|—|—|0|—|0|0.161|0.427|0.545|31.97|
|p_soft|22/22|5|—|—|—|—|—|0|—|0|0.178|0.440|0.544|31.23|
|fft_soft|22/22|5|—|—|—|—|—|0|—|0|0.178|0.440|0.544|27.10|
|nie_native|22/22|5|—|—|—|—|—|0|—|4|0.588|0.883|0.935|24.17|

### 实际开方门 · 独立材料配对 95% CI

|对照|分组|指标|独立材料|均值差|95% CI|
|---|---|---|---:|---:|---:|
|p_hard:fft_hard|2001_balanced|int_l2|0|—|—|
|p_hard:fft_hard|2001_balanced|iou|0|—|—|
|p_hard:fft_hard|2001_balanced|rel_l2|0|—|—|
|p_hard:fft_hard|2005_balanced|int_l2|0|—|—|
|p_hard:fft_hard|2005_balanced|iou|0|—|—|
|p_hard:fft_hard|2005_balanced|rel_l2|0|—|—|
|p_hard:fft_hard|2005_original|int_l2|0|—|—|
|p_hard:fft_hard|2005_original|iou|0|—|—|
|p_hard:fft_hard|2005_original|rel_l2|0|—|—|
|p_hard:fft_hard|fresnel|int_l2|0|—|—|
|p_hard:fft_hard|fresnel|iou|0|—|—|
|p_hard:fft_hard|fresnel|rel_l2|0|—|—|
|p_hard:hard|2001_balanced|int_l2|0|—|—|
|p_hard:hard|2001_balanced|iou|0|—|—|
|p_hard:hard|2001_balanced|rel_l2|0|—|—|
|p_hard:hard|2005_balanced|int_l2|0|—|—|
|p_hard:hard|2005_balanced|iou|0|—|—|
|p_hard:hard|2005_balanced|rel_l2|0|—|—|
|p_hard:hard|2005_original|int_l2|0|—|—|
|p_hard:hard|2005_original|iou|0|—|—|
|p_hard:hard|2005_original|rel_l2|0|—|—|
|p_hard:hard|fresnel|int_l2|0|—|—|
|p_hard:hard|fresnel|iou|0|—|—|
|p_hard:hard|fresnel|rel_l2|0|—|—|
|p_soft:fft_soft|2001_balanced|int_l2|0|—|—|
|p_soft:fft_soft|2001_balanced|iou|0|—|—|
|p_soft:fft_soft|2001_balanced|rel_l2|0|—|—|
|p_soft:fft_soft|2005_balanced|int_l2|0|—|—|
|p_soft:fft_soft|2005_balanced|iou|0|—|—|
|p_soft:fft_soft|2005_balanced|rel_l2|0|—|—|
|p_soft:fft_soft|2005_original|int_l2|0|—|—|
|p_soft:fft_soft|2005_original|iou|0|—|—|
|p_soft:fft_soft|2005_original|rel_l2|0|—|—|
|p_soft:fft_soft|fresnel|int_l2|0|—|—|
|p_soft:fft_soft|fresnel|iou|0|—|—|
|p_soft:fft_soft|fresnel|rel_l2|0|—|—|
|p_soft:soft|2001_balanced|int_l2|0|—|—|
|p_soft:soft|2001_balanced|iou|0|—|—|
|p_soft:soft|2001_balanced|rel_l2|0|—|—|
|p_soft:soft|2005_balanced|int_l2|0|—|—|
|p_soft:soft|2005_balanced|iou|0|—|—|
|p_soft:soft|2005_balanced|rel_l2|0|—|—|
|p_soft:soft|2005_original|int_l2|0|—|—|
|p_soft:soft|2005_original|iou|0|—|—|
|p_soft:soft|2005_original|rel_l2|0|—|—|
|p_soft:soft|fresnel|int_l2|0|—|—|
|p_soft:soft|fresnel|iou|0|—|—|
|p_soft:soft|fresnel|rel_l2|0|—|—|

## Fresnel 受限成本的粗 Fourier 方向

|测量族|方法|合格观测|训练复场|严格留源|独立留收|
|---|---|---:|---:|---:|---:|
|2001_balanced|hard|4|1.000|1.000|1.000|
|2001_balanced|p_hard|4|1.000|1.000|1.000|
|2001_balanced|fft_hard|4|1.000|1.000|1.000|
|2001_balanced|soft|4|0.102|0.134|0.105|
|2001_balanced|p_soft|4|0.111|0.154|0.137|
|2001_balanced|fft_soft|4|0.121|0.161|0.141|
|2005_original|hard|6|0.206|0.329|—|
|2005_original|p_hard|6|0.389|0.684|—|
|2005_original|fft_hard|6|0.222|0.465|—|
|2005_original|soft|6|0.212|0.365|—|
|2005_original|p_soft|6|0.224|0.443|—|
|2005_original|fft_soft|6|0.299|0.502|—|
|2005_balanced|hard|12|0.317|0.790|0.690|
|2005_balanced|p_hard|12|0.311|0.791|0.709|
|2005_balanced|fft_hard|12|0.326|0.807|0.709|
|2005_balanced|soft|12|0.294|0.901|0.742|
|2005_balanced|p_soft|12|0.358|0.879|0.730|
|2005_balanced|fft_soft|12|0.355|0.896|0.748|

## RTX 4060 多频 6λ 与 8λ

6λ/96² 的正式预测和独立留源复算等待封存。

6λ/128² 的正式预测和独立留源复算等待封存。

8λ/128² 的正式预测和独立留源复算等待封存。

