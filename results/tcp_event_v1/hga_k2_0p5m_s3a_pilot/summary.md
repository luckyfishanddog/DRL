# HGA-K2 S3a-only 六组端到端实验

统一入口直接调用既有 S3a；无 S2、分支恢复或其他回退。轻量路径关闭仲裁事件记录。
固定原始 VALIDATION 几何、任务集、种子20261129；μ20、λ10、α20、200000有效子代；原初始化、EXPLICIT、ROUTE_CYCLE、VND TCP cap=2、certify=False。
SD=3.5m、DD=3.0m、完整X/Y与连续MOVE/SETUP/WELD/POST/WAIT检查保持不变。

历史 S0 的 NATIVE_TCP_OPERATION_EVENT_V1 对应保留的 tcp_dispatch_templates 固定顺序贪心；历史参数、几何种子及预算匹配，直接读取，未重算。
历史500组：497/500可行（99.4%）、3死锁；耗时均值340.482s，中位332.279s，最大624.374s；可行Cmax均值7148.439s，中位7020.557s。
历史CPU为AMD EPYC 7763（40并发）；本次本地CPU、并发及库版本见CSV。每个worker首例计入冷JIT，后续复用编译。硬件不同，不把耗时比解释为纯软件加速比。

|排样|原子数|S0状态|S0 Cmax(s)|S0耗时(s)|S3a状态|S3a Cmax(s)|初始化(s)|搜索(s)|总耗时(s)|有效子代|
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
|scale_validation_0129|155|DEADLOCK||606.056|FEASIBLE|6824.476|140.241|2917.395|3057.636|200000|
|scale_validation_0136|135|DEADLOCK||478.399|FEASIBLE|7842.424|140.253|2866.877|3007.130|200000|
|scale_validation_0347|127|DEADLOCK||446.114|FEASIBLE|5186.700|138.944|505.844|644.788|200000|
|scale_validation_0012|155|FEASIBLE|7522.528|392.534|FEASIBLE|6661.038|1.865|887.434|889.299|200000|
|scale_validation_0015|135|FEASIBLE|9018.707|358.842|FEASIBLE|8115.861|2.022|866.027|868.050|200000|
|scale_validation_0009|127|FEASIBLE|7488.478|294.482|FEASIBLE|6187.855|1.114|411.868|412.982|200000|

已结束6/6；S0选定样本3/6可行；S3a-only 6/6（100.0%）；保留原可行3/3；恢复原死锁3/3；完整200000子代6/6。
已结束样本总耗时：均值1479.981s，中位878.674s，最大3057.636s。目标单例1800s，硬上限3500s；TIME_LIMIT不计为完整实验或调度死锁。

七项验收（依任务书顺序）：[True, True, True, True, True, True, True]。全部通过。
S3a-only已成为统一默认TCP调度器，初始化、M1–M6、子代评价、VND TCP候选和最终结果复用均走同一入口；S0的tcp_dispatch_templates保留为显式对照。S2搜索、S2-first/S3a回退、S3a-first/S2回退及预算扫描入口已移除。共享底层前驱约束与安全检查保留；独立调度实验的历史报告读取逻辑保留。
本阶段未运行全量3000教师、GNN训练、独立50组实验或S0重算；未生成独立认证、备份和额外诊断文件。

三组共同可行对照的配对Cmax变化：0009 −17.368%，0012 −11.452%，0015 −10.011%；平均配对变化−12.944%。本次是指定六组的工程验证，不代表随机500组或3000组的总体成功率。
4例在1800秒内，0129与0136分别3057.636秒、3007.130秒，超过30分钟目标但低于3500秒硬上限；七项验收全部通过。不能宣称所有样本均在30分钟内。66项针对性检查通过，入口清理后另复核3项通过；所有实际原生评价的numeric_failure计数均为0。
20万子代产生约50.7–55.5万次原生评价，其中VND候选约33.8–37.0万次。两例慢例的搜索耗时分别2917.395秒、2866.877秒，首例冷JIT计入初始化；这些完整实测均不包含S2。未另外进行内核分时剖析，因此不定量分摊S3a与VND的各自耗时。

正式教师、标签、模型及VALIDATION入口已统一使用S3a-only，并指向独立的新策略路径：

- `results/tcp_event_v1/hga_k2_0p5m_s3a_teachers/`
- `data/gnn_rule_guided/hga_k2_0p5m_s3a/`
- `models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m_s3a.pt`
- `results/tcp_event_v1/hga_k2_0p5m_s3a_validation/`

这些正式训练产物本阶段尚未创建；GNN默认权重路径与新模型路径一致。

旧产物清理已完成。用户明确回复“删除”后，已删除以下10个目标，合计92个文件、1,070,247,021字节（约1.07GB）。删除前逐项核对绝对路径位于DRL内，删除后确认目标均不存在，并核对17项保留文件仍存在且大小未变；未新增文件：

|已删除目标（相对DRL）|文件数|字节|
|---|---:|---:|
|results/tcp_event_v1/hga_k2_0p5m_teachers/|3|79538320|
|data/gnn_rule_guided/hga_k2_0p5m/|75|925610685|
|results/tcp_event_v1/hga_k2_0p5m_validation/|4|3934493|
|results/tcp_event_v1/unified_scheduler_pilot/|2|35462525|
|results/tcp_event_v1/gnn_local_pilot/|3|24382292|
|models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m.pt|1|286750|
|models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m_gat1.pt|1|269424|
|models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m_gat3.pt|1|307788|
|models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m_gat4.pt|1|326906|
|models/tcp_event_v1/gnn_vns_br_trajectory_pilot.pt|1|127838|

已检查依赖：gnn_local_pilot的选样、监督和模型使用旧HGA教师与旧GAT-2，已随上述产物清理。gnn_initialization的TRAIN来自已有WAG几何选样，VALIDATION只按几何任务数分层；其构建过程不使用HGA教师、标签或GNN模型，因此保留。原始TRAIN/VALIDATION/TEST JSONL、S0与S3a独立50组结果、无关模型与实验结果均保留。历史500组S0总体结果及本次六组对照已保存于本报告和results.csv。

工程验证与旧产物清理均已完成，可以进入后续3000组教师生成阶段，本阶段未启动。完成后的s3a-pilot入口直接复用保存的六组结果与本汇总，不再读取已删除的旧S0文件，不重复计算HGA。清理后4项针对性测试通过；实际CLI返回S3A_PILOT_REUSED、completed=6，未重新启动HGA。
