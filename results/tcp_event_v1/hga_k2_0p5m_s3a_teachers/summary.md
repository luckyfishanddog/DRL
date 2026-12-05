# S3a-only：3000组HGA-K2教师结果

策略 NATIVE_TCP_S3A_ONLY_V1；TCP_SCOPE_V1；仅使用0.5m TRAIN 3000/3000。
沿用原始layout_id、geometry_seed及现有固定任务集转换；不生成新排样，不改原子拆分。VALIDATION/TEST不参与教师生成。
S3a-only直接仲裁，无S2-first/S2回退/S3b；SD=3.5m、DD=3.0m及连续操作安全规则保持当前实现。
以下为已完成的S3a-only教师结果；本次清理完整保留教师CSV，未重新搜索或调度。

## 教师结果

完整200000有效子代：3000/3000；可行 3000；死锁 0；可行率 100.00%。
完整结果状态计数：{"FEASIBLE":3000}；ERROR/INCOMPLETE不计完成，恢复时补算。
完整路线可用 3000；已完成但没有完整路线 0。
教师总运行时间：均值 1033.997s，中位数 902.199s；累计 3101992.272s（各排样累计，不是并行墙钟时间）。
可行原生Cmax：均值 6093.999s，中位数 5957.135s；失败Cmax为空。
实际教师worker数：[56]；环境和计时口径保留在CSV中。
original、shortest=False、mu=20、lambda=10、alpha=20、200000有效子代、累计VND TCP cap=2；time_limit=inf、checkpoints=()、certify=False。
使用已有solution_record保存四机器人路线、分配和方向；复用HGA最后原生数组，不追加最终调度或独立认证。

## 输出与恢复

{"mu":20,"lambda_size":10,"alpha":20,"max_iterations":200000,"initialization_reference_limit":20,"vnd_max_passes":null,"vnd_candidate_cap":null,"pattern_mutation_probability":0.15,"direction_encoding":"EXPLICIT","vnd_objective":"ROUTE_CYCLE","vnd_tcp_candidate_cap":2}
教师seed=20261129；科学配置=TCP_SCIENTIFIC_CONFIG_V1；策略=NATIVE_TCP_S3A_ONLY_V1。
教师/唯一汇总：results/tcp_event_v1/hga_k2_0p5m_s3a_teachers/teachers*.csv、summary.md。
教师CSV逐条flush并按100MB续片；当前策略完整教师记录可直接复用。全部教师路线、机器人分配、焊接顺序、方向、原生Cmax及运行记录完整保留。
本次仅清理指定派生产物；3000组教师和原始TRAIN、500组VALIDATION及TEST排样保留，未执行教师搜索、标签重建、模型训练或验证重跑。
