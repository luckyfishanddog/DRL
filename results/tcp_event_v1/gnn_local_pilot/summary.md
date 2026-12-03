# GNN-VNS-BR 本地轨迹 Pilot

仅使用已有0.5m TRAIN/VALIDATION；固定seed=20261129。无教师重跑、无标签75分片重建、无原GAT-2重跑、无TEST/HPC。
Baseline直接复用历史GAT-2结果，其上限180秒，实际时间列直接保留；新四方案统一20秒含最多5秒初始化。因此历史Baseline并非严格同上限消融。
历史Baseline未保存初始Cmax，留空；First Feasible与Best-of-6的初值配对取同seed的新Neighborhood与Init记录。
失败Cmax为空；DEADLOCK不表示物理不可行；复用原生评价数组，无最终重复调度。

|方案|完成/20|可行率|Cmax均值/中位(s)|对原GAT-2胜/平/负|对HGA-K2胜/平/负|时间均值/中位(s)|原生评价均值|
|---|---:|---:|---:|---:|---:|---:|---:|
|Baseline|20/20|100.0%|9019.139/9138.679|0/20/0|0/0/20|3.656/3.199|388.4|
|Init|20/20|100.0%|8699.234/8652.220|11/0/9|0/0/20|2.562/2.413|468.6|
|Neighborhood|20/20|100.0%|8972.027/8975.813|10/0/10|0/0/20|2.482/1.631|460.3|
|Init+Neighborhood|20/20|100.0%|9152.353/9247.179|8/0/12|0/0/20|2.262/1.695|394.9|
|Full|20/20|100.0%|9152.335/9259.056|8/0/12|0/0/20|2.271/1.617|407.9|

## 初始化配对

VALIDATION实际配对 20/20。
First Feasible初始Cmax均值/中位：11020.771/10929.612；Best-of-6：11020.771/10929.612。
Best-of-6胜/平/负：0/20/0；平均配对变化 0.000%。
初始化可行数：First Feasible 20/20；Best-of-6 20/20。
两者初始化原生调用均值：3.0/6.0；初始化秒均值：0.123106/0.209057。
initial_candidates表示实际构造尝试数，initial_distinct_candidates表示去重后的完整方案数；并不保证存在6个可行方案。
TRAIN首个可行/Best-of-6初值有效数：30/30、30/30；初始Cmax均值/中位：11317.072/11105.258、11317.072/11105.258。
TRAIN的首个可行值是同一次Best-of-6构造中先遇到的原生可行方案，无额外初始化调度。

## 训练数据与微调

实际TRAIN 30/30；每组最多5个不同完整可行状态，共31471个候选标签。统计：`{"states":149,"pairs":38144,"FEASIBLE":14398,"DEADLOCK":11301,"INFEASIBLE":5772,"NUMERIC_FAILURE":0,"candidate_native_evaluations":29570}`。
完整layout划分训练/内部留出：24/6。A教师、B最佳初始化及C实际改进/扰动/停滞状态按路线与方向去重。
来源标记计数：`{"teacher":30,"initial":30,"improvement":77,"perturbation":13,"stagnation":33}`；同一路线可兼具多个访问事件标记，不能将标记数相加当成状态数。
候选由推理共用的candidate_actions生成，双源每邻域共享60；失败候选无Cmax，NUMERIC_FAILURE=-1不入排序；pair只比较两FEASIBLE。

固定样本：
TRAIN：scale_train_1398, scale_train_1958, scale_train_1736, hga_iafgi_0p5_0100, scale_train_1799, scale_train_1847, scale_train_0635, scale_train_2126, scale_train_2882, scale_train_2638, scale_train_2654, scale_train_0837, scale_train_1930, scale_train_2993, scale_train_0842, scale_train_1635, scale_train_2474, hga_iafgi_0p5_0337, scale_train_2945, scale_train_0774, scale_train_0898, scale_train_2181, scale_train_2968, scale_train_1671, scale_train_0537, hga_iafgi_0p5_0245, scale_train_0742, hga_iafgi_0p5_0080, scale_train_2278, scale_train_1446
VALIDATION：scale_validation_0410, scale_validation_0051, scale_validation_0033, scale_validation_0160, scale_validation_0183, scale_validation_0319, scale_validation_0468, scale_validation_0084, scale_validation_0016, scale_validation_0248, scale_validation_0307, scale_validation_0326, scale_validation_0421, scale_validation_0465, scale_validation_0214, scale_validation_0411, scale_validation_0272, scale_validation_0459, scale_validation_0363, scale_validation_0328

原GAT-2权重增量微调12轮，lr=1e-4，两层hidden64/heads4和12/4/16维特征不变。最佳epoch=11，训练秒=21.627。
初始内部留出指标：`{"held_train_loss":0.9026194701592127,"held_feasibility_loss":0.5007831037044526,"held_rank_loss":0.40183636943499246,"held_pair_accuracy":0.8977864583333334,"held_pair_count":7680}`；最佳epoch指标：`{"epoch":11,"train_loss":0.676935984807856,"train_feasibility_loss":0.41468552932017994,"train_rank_loss":0.2622504583677324,"held_train_loss":0.7011594365040461,"held_feasibility_loss":0.41775640696287153,"held_rank_loss":0.28340303351481755,"held_feasibility_accuracy":0.8380248466740053,"held_precision":0.8560898560898561,"held_recall":0.797319385420072,"held_f1":0.8256601218686528,"held_pair_accuracy":0.9134114583333334,"held_label_count":6359,"held_pair_count":7680,"max_gradient_norm":4.060057640075684}`。
内部留出排序改善须与独立搜索Cmax结果分别判断，不能以训练拟合推断超越教师。

## 搜索改善与配对解释

配对变化=100×mean((本方案Cmax−同例参考Cmax)/同例参考Cmax)，正数表示变差；它与两个Cmax总体均值的比值不同。
|方案|初始到最终平均改善|对原GAT-2平均配对变化|对HGA-K2平均配对差距|
|---|---:|---:|---:|
|Init|20.646%|-2.309%|+29.696%|
|Neighborhood|18.028%|+0.775%|+33.515%|
|Init+Neighborhood|16.642%|+2.319%|+35.937%|
|Full|16.428%|+2.768%|+36.287%|
Init+Neighborhood 对 Init：20例，胜/平/负=8/0/12，平均配对变化=+5.506%。
Full 对 Init+Neighborhood：20例，胜/平/负=11/5/4，平均配对变化=+0.526%。

Best-of-6继续使用同一seed的随机流完成后续构造，额外消耗的随机数会改变之后的锚点/探索序列。因此初值相同时，Init与Baseline或Neighborhood的终值差异不能归为初始化Cmax改善。
扩展邻域同时调整源机器人、alpha、anchors、候选数、Top-K、扰动数，并按本轮要求关闭不确定性替换、严格评价Top-5；本实验评价整个扩展配置，不能单独识别双源的因果贡献。

## 最终判断

1. Best-of-6暂不作为默认：本批初值完全相同，初始化多做约一倍原生调用；保留消融入口。
2. 轨迹监督改善内部留出拟合；独立Full对未微调Init+Neighborhood为11/5/4，配对平均+0.526%，没有稳定的最终Cmax收益。
3. 双机器人扩展配置对相同Best-of-6的Init为8/0/12，配对平均+5.506%，本批不支持作为质量升级。
4. Full对原GAT-2为8/0/12，平均配对变化+2.768%；没有实际总体提升。
5. 暂不建议迁移HPC直接扩量。先解决可行初值多样性、由两台活跃机器人转向更多机器人时的协调重分配，以及有限Top-K中可行改进动作的命中。
spatial静态构造优先每轨单机器人以降低冲突；空目标路线主要靠M1启动，而其他交换邻域需要非空目标，限制了单步可行重分配的连接性。这是基于实现与本批初值的瓶颈推断，不是物理不可行证明。
本CSV未保存逐构造native状态，不能从全选spatial推断其他构造全部失败；训练状态/候选的真实分类见已保存监督数据。

## 实现与执行

- src/mrta_search/gnn_vns_br.py：initialize_feasible两模式、candidate_actions双源共享预算、run_gnn_vns_br可行轨迹回调和全局最优保留、train_feasibility_ranker原权重微调。
- scripts/run_gnn_vns_br.py：build_k2_supervision只以可行状态继续，新增现有入口的pilot阶段、固定选择、监督保存/续跑、微调及四新方案实测。
- tests/test_gnn_initialization.py覆盖选优/去重/截止、双源预算、严格Top-5、失败状态过滤、扰动保优和增量训练；tests/test_baseline_common.py仅修正旧mock的native_code。
- 指定解释器D:\pybullet_test\.venv\Scripts\python.exe，在DRL下执行；每进程Numba/BLAS/Torch单线程。合成小例JIT预热不计入单例搜索时间，未追加最终调度。
- 复用命令：python -B -u -X utf8 scripts/run_gnn_vns_br.py pilot-all；已保存layout/方案会跳过。仅刷新汇总用pilot-summary，不运行算法。

## HPC复制清单（本轮未迁移）

- 代码：DRL/src/原有Python包（含当前mrta_search、mrta_baselines、mrta_reference），scripts/run_gnn_vns_br.py、run_fixed_taskset_experiment.py、run_hga_k2_0p5m_train.py、run_hga_tcp_candidate_cap_2_validation_100.py，以及项目现有pyproject.toml依赖说明。
- 模型：models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m.pt、gnn_vns_br_trajectory_pilot.pt。
- 数据：本目录trajectory_supervision.pt、results.csv；data/weld_layout/scale1000_0p5m/train.jsonl和validation.jsonl；results/tcp_event_v1/hga_k2_0p5m_teachers/teachers.csv；results/tcp_event_v1/hga_k2_0p5m_validation/hga_k2.csv和gnn_depths.csv。
- 若复现同一选样还需results/tcp_event_v1/gnn_initialization/initialization.csv，用于排除此前50/100组；无需复制TEST或其他历史实验产物。
- 本阶段不需要复制或重建75份旧标签分片。

## 交付复核

2026-12-03使用指定解释器完成：初始化、方向与调度回归148项通过，另有联合训练/失败标签相关8项通过，共156项；无失败。pytest使用`-B`、`-p no:cacheprovider`，未新增测试文件或缓存文件。

130条CSV记录的完整主键无重复（30 TRAIN和20×5 VALIDATION）。20条Baseline的Cmax、运行时间与原生调用逐字段等于既有GAT-2记录，layout/geometry_seed/atomic_task_count/seed与既有HGA-K2对应。80个新方案全部原生可行，初始调用均≤32、初始化均≤5秒、总运行均<20秒，最终Cmax均不超过本次初值。新运行最长7.780秒，最多56轮，均未用尽20秒/200轮上限；现阶段的停滞不能归因于总时间预算不足。

监督文件只读复核通过：149个状态均为FEASIBLE且路线/方向不重复；所有38,144对都由两个真实可行候选组成，失败候选Cmax为None；模型参数28,266，12/4/16维输入与原模型归一化一致，原权重文件未覆盖。

已保存图中的实际处理负载：30个初始化状态全部只有两台机器人活跃；教师状态28个启用四台、2个启用三台。最大单机器人处理负载占比均值为初始化55.958%、教师37.761%。这为“快速空间构造可行但分配偏集中”的瓶颈提供直接证据，比例不含等待与空驶，不能替代原生Cmax。

对6个内部留出TRAIN的30个状态进行只读动作评分复核，复用已有候选标签、不调用调度器：两模型每邻域Top-5合计均选688个候选，可行数原模型307、新模型317；30个状态的完整候选集合均存在可行改善动作，但Top-5含改善的状态数两模型同为25/30。排序拟合提升尚未提高这批状态上的改善动作命中率，与独立搜索没有稳定收益一致。该复核仅使用TRAIN内部留出，不用于重新选择模型或调整VALIDATION参数。

四份获准新产物：results.csv约36KB、summary.md、trajectory_supervision.pt=24,335,277字节、gnn_vns_br_trajectory_pilot.pt=127,838字节，全部小于100MB。除此以外仅修改现有代码、测试和README，没有启动HPC或新增其他项目产物。
