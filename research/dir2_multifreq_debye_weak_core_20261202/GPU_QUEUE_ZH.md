# 大网格 64²／128² CUDA 自动等待

本轮后台等待器已登记。等待器先在本机读取 P-CIE 正式计划各完成回执，优先任务仍未结束时不连接 XINAN。放行后复用 P-CIE 对 GPU 的只读检查，连续取得三次空闲，持有同一个 P-CIE 优先锁及 Carve/Part2 两份现行共享 lease，锁内再次查询。只有在锁内空闲后，才把六个公开合成算子上传到 DIR2 专有远端目录。上传后还会再查一次空闲，确保除桌面外没有其他 GPU 进程。

运行用 Part2 的同一固定远端 Python 和 Track A 自带的 Torch/cuDSS 0.4 包装与 DLL。既有文件只读。数值程序只使用独立解析圆柱，从小到大验证条件良好的 64²／128² 复材料五频端口体系。在数字分解前检查 cuDSS 的计划显存上界。对每个矩阵核对 CPU 同系统、单分解合并 RHS 和朴素的前向/转置分别分解。用线性方程和完整散射端口、Jacobian 实测检查 CUDA 解，不发送盲真值。

本地 gpu_waiter_receipt.json 记录等待进程登记，gpu_dir2_waiter.log 记录优先回执变化。启动时写一次 gpu_validation_attempt.json，网络结果不确定时保留记录并禁止重复提交。远端预检或数值失败则返回 GPU_REMOTE_STATUS.json。完整测量返回 GPU_CUDA_AUDIT.json。传输或准备失败若发生在远端 GPU 启动前，记录 GPU_STAGE_FAILURE.json。成功前不计任何 RTX 实测或加速。
