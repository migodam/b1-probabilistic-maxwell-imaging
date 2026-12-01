# Track 3 配对统计

先按独立材料或实物对条件求平均，再计算对象间统计量。配对方向统一为正值有利于目标方法。
95% 区间用独立对象有放回抽样，固定随机种子 2026120103，10,000 次。单对象只列点估计。
对象或条件未完成时保留在计划分母。连续指标只用可评分结果，覆盖率与结果一起解读。

## 完成情况

| 队列 | 方法 | 已评分条件 / 计划 | 全条件已评分对象 / 计划 | 留出评分错误 |
| --- | --- | ---: | ---: | ---: |
| Supplemental | d_margin | 20/20 | 20/20 | 0 |
| Supplemental | d_amplitude | 20/20 | 20/20 | 0 |
| Supplemental | voxel | 20/20 | 20/20 | 0 |

## 绝对指标

| 队列 | 方法 | 指标 | 组内对象均值的中位数 | 已评分对象 / 适用 |
| --- | --- | --- | ---: | ---: |
| Supplemental | d_margin | training | 0.6686 | 20/20 |
| Supplemental | d_amplitude | training | 0.6503 | 20/20 |
| Supplemental | voxel | training | 0.642 | 20/20 |
| Supplemental | d_margin | material_nrmse | 0.9269 | 20/20 |
| Supplemental | d_amplitude | material_nrmse | 0.936 | 20/20 |
| Supplemental | voxel | material_nrmse | 0.927 | 20/20 |
| Supplemental | d_margin | interior_nrmse | 0.9042 | 20/20 |
| Supplemental | d_amplitude | interior_nrmse | 0.8929 | 20/20 |
| Supplemental | voxel | interior_nrmse | 0.9013 | 20/20 |
| Supplemental | d_margin | background_peak_rms | 0.08124 | 20/20 |
| Supplemental | d_amplitude | background_peak_rms | 0.09038 | 20/20 |
| Supplemental | voxel | background_peak_rms | 0.0812 | 20/20 |
| Supplemental | d_margin | iou | 0.08012 | 20/20 |
| Supplemental | d_amplitude | iou | 0.07746 | 20/20 |
| Supplemental | voxel | iou | 0.08012 | 20/20 |
| Supplemental | d_margin | component_count_abs_error | 3.5 | 20/20 |
| Supplemental | d_amplitude | component_count_abs_error | 3 | 20/20 |
| Supplemental | voxel | component_count_abs_error | 3 | 20/20 |
| Supplemental | d_margin | hole_count_abs_error | 1 | 20/20 |
| Supplemental | d_amplitude | hole_count_abs_error | 0.5 | 20/20 |
| Supplemental | voxel | hole_count_abs_error | 0.5 | 20/20 |
| Supplemental | d_margin | recovery | 0 | 20/20 |
| Supplemental | d_amplitude | recovery | 0 | 20/20 |
| Supplemental | voxel | recovery | 0 | 20/20 |
| Supplemental | d_margin | hold_source_and_receiver | 0.6717 | 20/20 |
| Supplemental | d_amplitude | hold_source_and_receiver | 0.652 | 20/20 |
| Supplemental | voxel | hold_source_and_receiver | 0.6503 | 20/20 |

## 配对改进

| 队列 | 目标方法 | 对照 | 指标 | 平均改进 | 95% 区间 | 已配对对象 / 适用 | 胜／平／负 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Supplemental | d_margin | voxel | training | -0.008236 | [-0.0249, 0.002547] | 20/20 | 7/6/7 |
| Supplemental | d_amplitude | voxel | training | 0.008444 | [-0.01155, 0.02658] | 20/20 | 10/5/5 |
| Supplemental | d_margin | voxel | material_nrmse | -0.001635 | [-0.003933, 6.945e-05] | 20/20 | 5/6/9 |
| Supplemental | d_amplitude | voxel | material_nrmse | -0.009694 | [-0.02866, 0.007542] | 20/20 | 2/5/13 |
| Supplemental | d_margin | voxel | interior_nrmse | -0.001993 | [-0.004539, -9.976e-05] | 20/20 | 5/6/9 |
| Supplemental | d_amplitude | voxel | interior_nrmse | -0.002018 | [-0.006926, 0.00307] | 20/20 | 3/5/12 |
| Supplemental | d_margin | voxel | background_peak_rms | 0.0005105 | [-0.0002211, 0.001366] | 20/20 | 8/6/6 |
| Supplemental | d_amplitude | voxel | background_peak_rms | -0.01307 | [-0.03871, 0.009735] | 20/20 | 3/5/12 |
| Supplemental | d_margin | voxel | iou | 0.00125 | [-0.001581, 0.004583] | 20/20 | 6/7/7 |
| Supplemental | d_amplitude | voxel | iou | 0.007422 | [-0.003459, 0.02561] | 20/20 | 10/5/5 |
| Supplemental | d_margin | voxel | component_count_abs_error | 0.05 | [-0.4, 0.6] | 20/20 | 3/13/4 |
| Supplemental | d_amplitude | voxel | component_count_abs_error | 0.6 | [0.1, 1.2] | 20/20 | 7/11/2 |
| Supplemental | d_margin | voxel | hole_count_abs_error | -0.05 | [-0.15, 0] | 20/20 | 0/19/1 |
| Supplemental | d_amplitude | voxel | hole_count_abs_error | 0.05 | [-0.15, 0.3] | 20/20 | 1/18/1 |
| Supplemental | d_margin | voxel | recovery | 0 | [0, 0] | 20/20 | 0/20/0 |
| Supplemental | d_amplitude | voxel | recovery | 0 | [0, 0] | 20/20 | 0/20/0 |
| Supplemental | d_margin | voxel | hold_source_and_receiver | -0.005112 | [-0.01519, 0.001947] | 20/20 | 8/6/6 |
| Supplemental | d_amplitude | voxel | hold_source_and_receiver | 0.008606 | [-0.005545, 0.02328] | 20/20 | 9/5/6 |

逐条件的有符号差值、适用条件和各失败类别见同目录 CSV。
