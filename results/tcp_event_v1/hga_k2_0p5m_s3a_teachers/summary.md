# S3a-only：3000组HGA-K2教师与GAT-2监督训练

策略 NATIVE_TCP_S3A_ONLY_V1；TCP_SCOPE_V1；仅使用0.5m TRAIN 3000/3000。
沿用原始layout_id、geometry_seed及现有固定任务集转换；不生成新排样，不改原子拆分。VALIDATION/TEST不参与教师、标签、归一化或训练。
S3a-only直接仲裁，无S2-first/S2回退/S3b；SD=3.5m、DD=3.0m及连续操作安全规则保持当前实现。
本轮不读取、删除或覆盖旧策略目录，不将旧结果作为当前完成记录；本次全体3000例重新搜索。

## 教师结果

完整200000有效子代：0/3000；可行 0；死锁 0；可行率 尚无完整结果。
完整结果状态计数：{}；ERROR/INCOMPLETE不计完成，恢复时补算。
完整路线可用 0；已完成但没有完整路线 0。
教师总运行时间：尚无完整结果；累计 0.000s（各排样累计，不是并行墙钟时间）。
可行原生Cmax：尚无完整结果；失败Cmax为空。
实际教师worker数：[]；环境和计时口径保留在CSV中。
original、shortest=False、mu=20、lambda=10、alpha=20、200000有效子代、累计VND TCP cap=2；time_limit=inf、checkpoints=()、certify=False。
使用已有solution_record保存四机器人路线、分配和方向；复用HGA最后原生数组，不追加最终调度或独立认证。

## 监督标签

有效分片 0/75，每40个排样一片，单文件小于100MB；已保存 0/3000 排样记录。
实际标签worker数：[]；跨分片最多56任务并发，每worker内Torch/Numba/BLAS单线程。
标签与状态计数：{}。
没有候选标签的排样 0：[]。
有完整教师路线时使用原始状态及最多1个受控局部扰动，沿用现有M1-M6动作与缓存。结构非法动作先屏蔽。
FEASIBLE=1，DEADLOCK/INFEASIBLE=0，NUMERIC_FAILURE=-1且排除损失；仅在两个FEASIBLE候选之间根据真实Cmax建立排序对。
失败无路线时保留空标签记录，不用WAG或贪心替代；空标签排样不算负样本。

## GAT-2

节点/机器人12维、边4维、动作16维、7种关系；两层GAT，hidden=64，heads=4，原有双头BCE+Pairwise。
完整layout_id固定划分2400训练/600内部留出，seed=20261126、Adam lr=3e-4、24轮；类别权重只用训练子集。
训练尚未完成，无正式训练损失、内部留出指标或新checkpoint。

## 输出与恢复

{"mu":20,"lambda_size":10,"alpha":20,"max_iterations":200000,"initialization_reference_limit":20,"vnd_max_passes":null,"vnd_candidate_cap":null,"pattern_mutation_probability":0.15,"direction_encoding":"EXPLICIT","vnd_objective":"ROUTE_CYCLE","vnd_tcp_candidate_cap":2}
教师seed=20261129；科学配置=TCP_SCIENTIFIC_CONFIG_V1；策略=NATIVE_TCP_S3A_ONLY_V1。
教师/逐轮指标/唯一汇总：results/tcp_event_v1/hga_k2_0p5m_s3a_teachers/teachers*.csv、training.csv、summary.md。
标签：data/gnn_rule_guided/hga_k2_0p5m_s3a/labels_001.pt至labels_075.pt；模型：models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m_s3a.pt。
CSV逐条flush并按100MB续片。当前策略完整教师和分片直接复用；中断后补未完成项，训练在最终保存前中断则复用标签重训24轮。
本阶段不运行Pilot、500例验证、初始化50/100实验或其他GAT深度。未完成不能宣称正式实验结论。
