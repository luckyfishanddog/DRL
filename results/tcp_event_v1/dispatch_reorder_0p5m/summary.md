# 固定安全约束下的动态任务调度：50组0.5m对照

输入直接复用spacing_deadlock_0p5_layouts.jsonl和spacing_deadlock_50.csv。原WAG original初始化50/50重建一致：19可行、31派工死锁。未运行VNS、IAFGI、旧64节点回溯、路线Insertion/Move/Swap或GNN。
每例S0/S1/S2使用同一完整任务分配、逐任务固定方向和原始第一任务进入点作为初始TCP。没有重新选择方向或切分/重新归属。
共用tcp_conflict/tcp_forbidden/tcp_earliest_start，SD=3.5m、DD=3.0m完整X/Y判定、epsilon和闭合端点不变。调度内使用同一个原生连续运动与WAIT检查，无独立认证、无重复终评。

|策略|完成/50|可行数/率|恢复原31死锁|保持原19可行|剩余失败|运行中位/最大(s)|可行Cmax均值(s)|可行总WAIT均值(s)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|S0|50/50|19 (38.0%)|0|19|31|0.000286/0.000754|5067.277|13.150|
|S1|50/50|26 (52.0%)|7|19|24|0.001017/0.007085|5127.275|143.676|
|S2|50/50|43 (86.0%)|24|19|7|0.001579/0.234368|5224.335|310.680|

S0单次时间取本轮必须重建初始化时的同一原生结果缓存，未再调用贪心调度；S1/S2计时不含进程启动和零任务JIT预热。S2包含已复用的S1根节点时间，分支节点数包含该根节点。
S1按机器人原路线先尝试首个未完成任务；仅其完整操作链受阻时检查该机器人所有其他剩余任务，按最早安全开始/空驶/原位置选替代。完整任务链通过后才提交，不打断已开始的任务。
任务链提交是规划事务，物理操作仍允许跨机器人并行。每条动态MOVE从初始TCP或上一条实际完成任务末端重建。不同于固定操作序列的旧提交顺序回溯。
S2只根据实际几何/WAIT阻塞对，添加操作级end(A)≤start(B)或反向约束，重新调用同一个原生动态调度。尚未提交的前驱约束会阻止目标任务，并允许尝试本机器人的其他剩余任务。
WAIT本身不被删除；涉及WAIT的分支使用该WAIT后紧接的真实操作作约束端点，完整原地等待区间仍检查。单例至多128个节点；BUDGET_LIMIT与BRANCH_SPACE_EXHAUSTED都不表示物理无解。

## 恢复与失败明细

|排样|S0|S1|S2|S2节点|S1/S2改变顺序位置数|
|---|---|---|---|---:|---:|
|scale_train_0355|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|8|7/10|
|scale_train_1646|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|2|14/49|
|scale_train_0739|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|BRANCH_SPACE_EXHAUSTED|87|0/9|
|scale_train_0511|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_2078|FIXED_NEXT_BLOCKED|FEASIBLE|FEASIBLE|1|5/5|
|scale_train_2404|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|4|0/0|
|scale_train_1070|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|8|9/15|
|scale_train_1730|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|20|2/7|
|scale_train_2702|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|train_42|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|BRANCH_SPACE_EXHAUSTED|5|0/0|
|scale_train_2831|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|6|0/7|
|scale_train_0481|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|4|10/11|
|scale_train_1073|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_2157|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|BRANCH_SPACE_EXHAUSTED|25|0/0|
|scale_train_1559|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|BUDGET_LIMIT|128|3/1|
|scale_train_1813|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_2291|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_0784|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_1453|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|8|2/3|
|scale_train_2153|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_1053|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|train_60|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_1966|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|2|2/4|
|scale_train_2446|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|BUDGET_LIMIT|128|0/3|
|scale_train_0345|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|14|0/19|
|scale_train_2963|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|6|9/20|
|scale_train_1078|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|BRANCH_SPACE_EXHAUSTED|7|0/0|
|scale_train_2589|FIXED_NEXT_BLOCKED|FEASIBLE|FEASIBLE|1|30/30|
|scale_train_0859|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_1616|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|2|2/38|
|scale_train_2482|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_0427|FIXED_NEXT_BLOCKED|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_2930|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_0512|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_0363|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|BUDGET_LIMIT|128|0/0|
|scale_train_0622|FIXED_NEXT_BLOCKED|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_0254|FIXED_NEXT_BLOCKED|FEASIBLE|FEASIBLE|1|2/2|
|scale_train_2991|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_2592|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|34|0/11|
|scale_train_2062|FIXED_NEXT_BLOCKED|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_1298|FIXED_NEXT_BLOCKED|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_0786|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_0431|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|2|0/0|
|scale_train_2051|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|2|1/5|
|train_15|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_2680|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|4|6/33|
|scale_train_0706|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_0734|FIXED_NEXT_BLOCKED|ALL_CANDIDATES_BLOCKED|FEASIBLE|8|13/17|
|scale_train_2524|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|
|scale_train_2921|FEASIBLE|FEASIBLE|FEASIBLE|1|0/0|

## 顺序改变和分支实际作用

以下机器人编号采用代码的0–3。changed_positions是完整/已提交序列中与原路线位置不同的任务数，不是排列逆序对数量。
S1：16个排样实际改变内部顺序，位置变化合计117项，成功提交的跳过选择38次；恢复原死锁的7例中，3例改变了内部顺序，4例内部任务顺序未变、仅操作提交/时间安排改变。
S2：21个排样实际改变内部顺序，位置变化合计299项，成功提交的跳过选择103次；恢复原死锁的24例中，18例改变了内部顺序，6例内部任务顺序未变、仅操作提交/时间安排改变。

**scale_train_2078 / S1**：完整可行，Cmax=4840.837266秒，改变5个任务位置。
- R0暂缓P12-W02-S01::job_004_012（MOVE前，完整原地WAIT冲突），先执行P12-W01-S01::job_004_012，随后在原机器人路线中返回完成被跳过任务。
- R2暂缓P13-W01-S01::seg_000（SETUP前，完整原地WAIT冲突），先执行P13-W03-S01::seg_000，随后在原机器人路线中返回完成被跳过任务。
原/新四条完整序列及时间线均保存在同例cases.jsonl记录，任务归属、任务方向、初始TCP保持原值。

**scale_train_0355 / S2**：完整可行，Cmax=5133.865637秒，改变10个任务位置。
- R2暂缓P19-W01-S01::seg_000（MOVE前，尚未满足操作前驱约束），先执行P14-W02-S01::seg_000，随后在原机器人路线中返回完成被跳过任务。
- R2暂缓P19-W01-S01::seg_000（MOVE前，尚未满足操作前驱约束），先执行P11-W04-S01::seg_000，随后在原机器人路线中返回完成被跳过任务。
- R2暂缓P11-W05-S01::seg_000（MOVE前，尚未满足操作前驱约束），先执行P09-W04-S01::seg_001，随后在原机器人路线中返回完成被跳过任务。
- 分支共8个节点；成功约束为：
  - R0 P02-W01-S01::job_007_012/MOVE结束 ≤ R2 P11-W03-S01::seg_000/MOVE开始。
  - R0 P02-W01-S01::job_007_012/MOVE结束 ≤ R2 P11-W05-S01::seg_000/MOVE开始。
  - R3 P13-W01-S01::job_000_007/MOVE结束 ≤ R2 P19-W01-S01::seg_000/MOVE开始。
原/新四条完整序列及时间线均保存在同例cases.jsonl记录，任务归属、任务方向、初始TCP保持原值。

## 剩余失败的直接阻塞

|排样|S2终止原因|节点|未完成任务|返回部分时间线中的直接阻塞证据|
|---|---|---:|---:|---|
|scale_train_0739|BRANCH_SPACE_EXHAUSTED|87|1|R3 P17-W01-S01::seg_000/WELD前的原地WAIT ← R2 P16-W04-S01::seg_000/WELD；等待位置(11.567,3.051)|
|train_42|BRANCH_SPACE_EXHAUSTED|5|1|R3 P11-W02-S01::seg_000/MOVE前的原地WAIT ← R1 P07-W01-S01::seg_000/MOVE；等待位置(17.311,6.700)|
|scale_train_2157|BRANCH_SPACE_EXHAUSTED|25|1|R3 P01-W04-S01::job_000_005/MOVE前的原地WAIT ← R1 P10-W03-S01::seg_000/WELD；等待位置(16.528,4.739)|
|scale_train_1559|BUDGET_LIMIT|128|4|R0 P08-W01-S01::job_000_004/MOVE前的原地WAIT ← R1 P18-W03-S01::seg_000/MOVE；等待位置(9.905,9.859)；R3 P16-W01-S01::seg_000/WELD前的原地WAIT ← R2 P20-W03-S01::seg_000/WELD；等待位置(12.350,0.500)|
|scale_train_2446|BUDGET_LIMIT|128|1|R1 P09-W01-S01::seg_003/MOVE前的原地WAIT ← R2 P08-W01-S01::job_000_005/WELD；等待位置(11.388,6.087)|
|scale_train_1078|BRANCH_SPACE_EXHAUSTED|7|1|R3 P07-W04-S01::seg_000/WELD前的原地WAIT ← R1 P07-W04-S01::seg_001/WELD；等待位置(19.931,3.895)|
|scale_train_0363|BUDGET_LIMIT|128|3|R0 P13-W04-S01::job_000_002/MOVE前的原地WAIT ← R1 P13-W04-S01::job_002_005/WELD；等待位置(5.898,8.633)；R0 P13-W01-S01::seg_000/MOVE前的原地WAIT ← R1 P13-W04-S01::job_002_005/WELD；等待位置(5.898,8.633)|

## 实验判断与下一步

1. 原固定任务顺序/确定性派工确实限制了这批固定分配的可行解空间：同样几何、安全约束、方向和初始TCP下，S1恢复原31死锁中的7例；S2总恢复24例，在S1之上额外恢复17例。
2. 原19个可行样本，S1保持19/19，S2保持19/19；没有用基线回退掩盖新调度回归，S1在全部50例都实际运行。
3. 收益属于内部任务选择、完整任务链规划与操作级顺序分支的组合，不能把所有恢复都归为内部重排。上述实际变化计数区分了路线未变但派工时序改变的案例。
4. 剩余7例中，预算耗尽3例、当前局部分支规则穷尽4例。预算耗尽均128节点；规则穷尽仅指本搜索树，不能作为所有排序、路径或物理空间无解的证明。
5. 直接证据主要是原地WAIT与已提交MOVE/WELD相冲突，而不只是简单的起点碰撞。值得针对这7例研究可验证的等待/撤离路径，但本轮不能据此证明空间避让必不可少，预算受限的分支仍有未探索空间。
6. S3未实施：当前DRL的src/scripts没有可直接复用、与这批几何和机器人绑定且经过运动学/三维机械臂碰撞验证的安全路径/等待位。没有生成任意偏移安全点，也没有把二维TCP检查当成三维机械臂证明。
7. 本机S1中位约1毫秒，S2中位约1.6毫秒、最大约0.234秒，作为有限恢复策略可接受；批量训练大量候选时仍须计入S2尾部耗时。上表Cmax/WAIT来自各策略不同可行子集，不代表Cmax优化优劣。
8. 支持下一阶段以显式启用的S1/S2环境开展GNN联合构造，先用S1、失败再进入S2；本轮不训练GNN，也不切换现有生产默认。历史贪心标签、模型和评价结果继续独立保留，不能将新旧调度目标混用。
实现文件：src/mrta_reference/tcp_scheduler.py新增可选原生任务选择和冲突搜索；原tcp_dispatch_templates及tcp_conflict/tcp_forbidden逻辑未改。tcp_earliest_start仅增加可选阻塞见证和操作前驱时间下界，默认行为保持原样；WAIT始终从原ready时刻开始检查。
src/mrta_baselines/common.py仅记录已发生的初始化原生耗时，进入正式搜索即释放这些实验计时键；scripts/run_spacing_deadlock_experiment.py增加dispatch-reorder阶段，未新增实验入口文件。
命令：D:\pybullet_test\.venv\Scripts\python.exe -B -u -X utf8 scripts/run_spacing_deadlock_experiment.py --stage dispatch-reorder --reorder-phase all。已保存50组原分配及S1/S2结果会复用；--reorder-phase summary只更新汇总。

## 文件与证据

results.csv每行一个排样/策略。cases.jsonl每行保存对应原生返回；S0同时保存唯一固定输入（ids、numeric routes、points、processing、parameters、directions、initial_tcp）。S1/S2记录原/新序列、原始阻塞、动态跳过证据、时间线、剩余阻塞与分支约束/节点轨迹。
directions按original_routes绑定；actual_directions按actual_routes排列，二者逐任务方向完全一致。operations数值列：duration,x0,y0,x1,y1,start,end,node,kind；kind=0 MOVE/1 SETUP/2 WELD/3 POST/4 WAIT，node按同例S0的ids解码。
skips列前27项为阻塞证据，最后一项为实际替代node。阻塞证据列：robot,node,kind,reason,blocker_robot,blocker_node,blocker_kind,branch_kind,original_position,candidate_row(9),blocker_row(9)。reason=0运动冲突、1原地WAIT冲突、2未满足前驱顺序、3数值异常。
只在完整可行时报告Cmax与总WAIT。部分时间线只是失败证据，不作为可行结果或Cmax参与比较。

## 交付复核

2026-12-03，指定解释器`D:\pybullet_test\.venv\Scripts\python.exe`，在DRL目录执行。初始化/方向/调度完整回归157项通过；新增数值异常与分支穷尽3项、初始化缓存/观察器4项通过；最后的部署零MOVE分支端点测试及相关回归5项通过（其中4项重复），合计165个不同测试案例通过。使用`-B`、`-p no:cacheprovider`，仅追加到既有测试文件。

150条案例与150条CSV记录完整、唯一。只读结构核对确认：完整结果的每个任务恰好执行一次，归属和逐任务方向不变；动态MOVE从上一实际位置出发，WAIT保持当前位置；所有成功分支的两个操作端点存在且顺序约束满足。该核对没有调用任何调度器、Cmax计算器或认证器。

补测覆盖了原始部署任务没有物理MOVE时的零时长顺序事件，防止首任务恢复为原位置后顺序约束被忽略。本50组全部668个节点的约束历史没有引用此类原始首任务MOVE，因此该边界补全不改变已经测得的50组结果，没有为此重跑调度实验。

原贪心`tcp_dispatch_templates`函数体、`tcp_conflict`和`tcp_forbidden`未修改。GNN代码、模型、数据集切分和历史实验文件未改。新增仅三份已获同意的产物：results.csv约20KB、summary.md、cases.jsonl约7.31MB，全部小于100MB；没有另建实验入口、日志、哈希或协议文件。
