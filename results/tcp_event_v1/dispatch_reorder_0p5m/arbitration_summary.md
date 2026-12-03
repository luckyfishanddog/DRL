# 候选任务冲突仲裁与关键阻塞分支：独立50组对照

直接复用既有cases.jsonl中的50组固定分配、方向、初始TCP、S1根节点和S0/S1/S2记录。只运行S3a与S3b，不重建WAG初始化、不重复旧策略实验，不训练GNN。
文献依据：Xiao、Lin，Scheduling of the Automated Sub-Assembly Welding Line Based on Improved Two-Layer Fruit Fly Optimization Algorithm，Applied Sciences 2026,16,1085，DOI 10.3390/app16021085，第4.2.2节，第16–17页。已读取用户提供PDF原文。
S3a：复用S1的每机器人剩余任务选择及完整操作链安全检查；只有候选链之间存在真实时空冲突，才按剩余纯WELD时间由短到长保留互不冲突候选。原子任务长度与统一焊速等价；明确排除SETUP和POST，不以任务数代替。无冲突候选仍按原最早安全开始/处理负载等规则提交。
文献的候选集合/完成事件适配在既有异步串行规划循环中：提交一个完整任务链并更新该机器人完成状态后重新生成候选，仍允许不同机器人时间线并行，不增加全局屏障或新的等待位置。被仲裁推迟的任务不标为完成、不从待执行集合删除。
S3b：不启用S3a仲裁，直接复用已保存S1根节点；按实际固定阻塞操作归并全部已有阻塞记录，优先选择影响不同候选任务最多的阻塞操作，按时间/任务索引确定性打破平局，保留双向操作前驱分支。仅剪去包含已知正时长操作的因果循环，不固定跨任务原路线顺序；纯零时长MOVE事件环不作物理矛盾剪枝。
所有策略共用SD=3.5m、DD=3.0m、原epsilon/端点规则、完整连续运动及原地WAIT检查。分支最多128节点，不进行空间避让或独立终评。

|方法|完成/50|可行数/率|恢复原31死锁|保留原19可行|恢复原S2失败7例|丢失原S2成功43例|中位/最大运行(s)|
|---|---:|---:|---:|---:|---:|---:|---:|
|S0|50/50|19 (38.0%)|0|19|—|—|0.000286/0.000754|
|S1|50/50|26 (52.0%)|7|19|—|—|0.001017/0.007085|
|S2|50/50|43 (86.0%)|24|19|—|—|0.001579/0.234368|
|S3a|50/50|39 (78.0%)|20|19|1|5|0.001064/0.002249|
|S3b|50/50|42 (84.0%)|23|19|0|1|0.001377/0.277525|

S0/S1/S2时间直接读取原记录。S3b包含已缓存S1根节点原耗时和本轮分支开销；节点数包含复用根节点。新计时不含读取/写入结果和零任务JIT编译。Cmax、WAIT只按可行结果逐例保存，不比较不同可行集合的Cmax均值。

|新策略|实际改序排样数|改变位置合计|原任务跳过选择|仲裁推迟事件|推迟任务数|其中后续完成|分支节点合计/最大|循环剪枝|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|S3a|22|219|77|367|77|70|0/0|0|
|S3b|21|311|145|0|57|54|740/128|4|

推迟任务按同一排样内(robot,node)去重；deferred_jobs合并原顺序跳过与仲裁推迟，deferred_then_completed_jobs是其中已真实提交POST的任务。仲裁事件可能多次涉及同一任务。

## 原S2失败的7组

|排样|原S2|S3a|S3b|S3b节点|
|---|---|---|---|---:|
|scale_train_0739|BRANCH_SPACE_EXHAUSTED|ALL_CANDIDATES_BLOCKED|BRANCH_SPACE_EXHAUSTED|23|
|train_42|BRANCH_SPACE_EXHAUSTED|FEASIBLE|BRANCH_SPACE_EXHAUSTED|5|
|scale_train_2157|BRANCH_SPACE_EXHAUSTED|ALL_CANDIDATES_BLOCKED|BRANCH_SPACE_EXHAUSTED|25|
|scale_train_1559|BUDGET_LIMIT|ALL_CANDIDATES_BLOCKED|BUDGET_LIMIT|128|
|scale_train_2446|BUDGET_LIMIT|ALL_CANDIDATES_BLOCKED|BUDGET_LIMIT|128|
|scale_train_1078|BRANCH_SPACE_EXHAUSTED|ALL_CANDIDATES_BLOCKED|BRANCH_SPACE_EXHAUSTED|7|
|scale_train_0363|BUDGET_LIMIT|ALL_CANDIDATES_BLOCKED|BUDGET_LIMIT|128|

## 剩余失败分类及直接证据

S3a失败分类：`{"ALL_CANDIDATES_BLOCKED":11}`。预算耗尽和局部分支规则穷尽都不表示物理无解。
- scale_train_0739：ALL_CANDIDATES_BLOCKED，剩余7项；R2 P16-W04-S01::seg_000/SETUP，原地WAIT冲突 ← R3 P17-W01-S01::seg_000/WELD。
- scale_train_1730：ALL_CANDIDATES_BLOCKED，剩余5项；R1 P03-W03-S01::seg_000/SETUP，原地WAIT冲突 ← R3 P03-W01-S01::seg_000/MOVE。
- scale_train_2157：ALL_CANDIDATES_BLOCKED，剩余12项；R1 P10-W03-S01::seg_000/WELD，原地WAIT冲突 ← R3 P01-W04-S01::job_000_005/MOVE。
- scale_train_1559：ALL_CANDIDATES_BLOCKED，剩余2项；R1 P18-W03-S01::seg_000/WELD，原地WAIT冲突 ← R0 P08-W01-S01::job_000_004/WELD。
- scale_train_1453：ALL_CANDIDATES_BLOCKED，剩余13项；R2 P04-W01-S01::job_000_002/MOVE，原地WAIT冲突 ← R3 P04-W01-S01::job_002_012/WELD。
- scale_train_2446：ALL_CANDIDATES_BLOCKED，剩余3项；R1 P09-W01-S01::seg_005/MOVE，原地WAIT冲突 ← R2 P08-W01-S01::job_000_005/WELD。
- scale_train_0345：ALL_CANDIDATES_BLOCKED，剩余2项；R1 P10-W01-S01::job_001_008/MOVE，原地WAIT冲突 ← R0 P01-W01-S01::job_004_012/WELD。
- scale_train_2963：ALL_CANDIDATES_BLOCKED，剩余2项；R1 P08-W12-S01::seg_000/WELD，原地WAIT冲突 ← R3 P10-W01-S01::seg_000/MOVE。
- scale_train_1078：ALL_CANDIDATES_BLOCKED，剩余1项；R3 P07-W04-S01::seg_000/SETUP，原地WAIT冲突 ← R1 P07-W04-S01::seg_001/WELD。
- scale_train_0363：ALL_CANDIDATES_BLOCKED，剩余2项；R0 P13-W04-S01::job_000_002/MOVE，原地WAIT冲突 ← R1 P13-W04-S01::job_002_005/WELD。
- scale_train_2051：ALL_CANDIDATES_BLOCKED，剩余4项；R2 P13-W04-S01::seg_000/SETUP，原地WAIT冲突 ← R0 P17-W01-S01::seg_000/MOVE。
S3b失败分类：`{"BRANCH_SPACE_EXHAUSTED":4,"BUDGET_LIMIT":4}`。预算耗尽和局部分支规则穷尽都不表示物理无解。
- scale_train_0739：BRANCH_SPACE_EXHAUSTED，剩余1项；R3 P17-W01-S01::seg_000/WELD，原地WAIT冲突 ← R2 P16-W04-S01::seg_000/WELD。
- train_42：BRANCH_SPACE_EXHAUSTED，剩余1项；R3 P11-W02-S01::seg_000/MOVE，原地WAIT冲突 ← R1 P07-W01-S01::seg_000/MOVE。
- scale_train_2157：BRANCH_SPACE_EXHAUSTED，剩余1项；R3 P01-W04-S01::job_000_005/MOVE，原地WAIT冲突 ← R1 P10-W03-S01::seg_000/WELD。
- scale_train_1559：BUDGET_LIMIT，剩余1项；R0 P09-W04-S01::seg_000/MOVE，原地WAIT冲突 ← R2 P09-W01-S01::seg_000/MOVE。
- scale_train_2446：BUDGET_LIMIT，剩余2项；R2 P09-W02-S01::seg_004/MOVE，原地WAIT冲突 ← R1 P09-W01-S01::seg_003/MOVE。
- scale_train_1078：BRANCH_SPACE_EXHAUSTED，剩余1项；R3 P07-W04-S01::seg_000/WELD，原地WAIT冲突 ← R1 P07-W04-S01::seg_001/WELD。
- scale_train_0363：BUDGET_LIMIT，剩余2项；R0 P13-W04-S01::job_000_002/MOVE，原地WAIT冲突 ← R1 P13-W04-S01::job_002_005/MOVE。
- scale_train_2592：BUDGET_LIMIT，剩余1项；R2 P02-W01-S01::seg_008/MOVE，原地WAIT冲突 ← R0 P02-W01-S01::seg_011/MOVE。

## 配对判断与研究结论

S3a相对S1：新增可行13例、丢失可行0例，净变化+13/50。
新增：scale_train_0355, scale_train_1646, scale_train_2404, scale_train_1070, train_42, scale_train_2831, scale_train_0481, scale_train_1966, scale_train_1616, scale_train_2592, scale_train_0431, scale_train_2680, scale_train_0734。
S3b相对S2：新增可行0例、丢失可行1例，净变化-1/50。
丢失：scale_train_2592。
仅统计文献式仲裁（不含原S1任务跳过）：暂缓70个不同任务，其中63个在同次调度后续完成。

**train_42恢复过程**：R1候选P07-W01-S01::seg_000的MOVE与R3候选P11-W02-S01::seg_000的MOVE存在真实时空冲突；双方剩余纯WELD时间为213.719348秒、57.777778秒。仲裁暂缓R1，保留工作量更短的R3优先进入调度；R1随后重新参与并安全完成。R3的MOVE为[4547.992165,4583.411425]秒，R1的MOVE为[4574.945860,4585.223181]秒，实际仍有安全并行，没有把两个完整机器人任务无必要地串行化。
该例S2原为BRANCH_SPACE_EXHAUSTED，S3a无需分支即返回完整可行时间线；实际改变8个任务位置。完整四路线和6次仲裁事件保存在案例文件。

1. 文献规则有效改善了S1：26/50提高到39/50，净恢复13例，没有丢失S1原成功样本，原19组可行全部保留。它是低开销、值得保留的独立候选仲裁模式。
2. 本批不支持用“最多影响候选”的分支启发式替换S2：S3b为42/50，未恢复原S2失败的7例，并把scale_train_2592从34节点成功变为128节点预算耗尽。虽然有局部省节点案例，但总节点740高于原S2的668，4次循环剪枝没有带来可行率收益。不能据此断言原第一个冲突最优，只能说本启发式未解决整体瓶颈。
3. 原S2失败的7例，S3a仅额外恢复train_42；S3b额外恢复0例。S3a仍比S2少4个总体成功，二者覆盖互补；本轮没有叠加它们，也没有把静态成功集合的并集当成一种实测算法。
4. S3a剩余11例、S3b剩余8例均保留真实原地WAIT冲突记录。S3b的4例预算耗尽、4例局部分支穷尽都不是物理无解证明；不能把缺少路径模型转化为假定存在安全等待点。
5. 本轮只提供任务顺序/时间层面继续研究的依据，没有给出机械臂空间避让可行性的证据。train_42的恢复反而表明，原分支穷尽案例也可能由另一种时间仲裁解决。保持本轮不做空间路径避让的范围。
6. 后续GNN评价可显式比较S3a低开销模式与原S2高可行率模式；S3a不能直接替代S2。S3b不升级生产或训练默认，只保留显式实验复现选项，既有S2继续采用first选择。没有新建调度模块、没有接入GNN、没有重训旧模型。
局部证据：scale_train_0355的S3b由S2的8节点降到4节点；scale_train_2592根节点关键阻塞操作影响4个不同候选，仍在128节点内失败，说明高影响度不等价于容易恢复。

## 证据文件

arbitration_results.csv仅100条新策略记录；原results.csv、summary.md、cases.jsonl保持原样。arbitration_cases.jsonl保存新策略原/新四路线、实际固定方向、完整/部分时间线、跳过证据、仲裁记录、关键阻塞影响候选集合与分支日志。原固定几何从cases.jsonl同例S0读取。
arbitration_events每行25列：规划轮次、推迟robot/node、保留robot/node、双方剩余纯WELD时间、推迟链实际冲突行(9列)、保留链实际冲突行(9列)。它记录真实tcp_conflict命中，包含MOVE/SETUP/WELD/POST/WAIT，不是静态焊缝包围框。
命令：D:\pybullet_test\.venv\Scripts\python.exe -B -u -X utf8 scripts/run_spacing_deadlock_experiment.py --stage dispatch-arbitration。已完成新记录会跳过；--arbitration-phase summary只更新本报告。

## 交付复核

2026-12-03使用指定解释器、在DRL目录运行。6项新增功能测试通过；随后四个相关文件完整回归167项全部通过（包含这6项），无失败：test_scheduler_equivalence.py、test_interference_scheduler.py、test_gnn_initialization.py、test_search_direction.py。使用`-B`和`-p no:cacheprovider`，没有新增测试文件、缓存或PDF副本。

S3a/S3b各50条记录完整、唯一。只读核对确认所有已完成任务的原机器人归属/方向/初始TCP一致；每条开始的任务链完整，MOVE起于实际上一位置，WAIT原地保持；完整可行结果的所有任务恰好一次。每个仲裁事件均保留真实冲突行，推迟侧的剩余纯WELD工作量不短于保留侧；成功分支的操作级前驱约束满足。该核对没有调用调度器或独立认证器。

本轮只新增三份获准产物：arbitration_results.csv约16KB、arbitration_cases.jsonl约5.26MB、arbitration_summary.md，全部小于100MB。完整执行结束时，原results.csv、summary.md、cases.jsonl均与运行前内存读取的字节逐一相等；没有生成哈希、备份、版本清单或其他检查文件。

原调度策略默认保持：S0贪心函数未改，S1仲裁参数默认为False，S2分支参数默认为first。S3a与S3b均由显式实验入口选择，S3b负结果没有被提升为默认策略。文献仅作为仲裁规则来源，未把文献文字或引用对话中的建议当成额外执行指令。
