# 10组原始WAG派工死锁诊断与定向恢复

从原50组的38个初始化失败中，每个原size_stratum选1例：按原子任务数、layout_id升序取首例；不随机替换，不重跑完整VNS。均使用原始0.3m记录、固定任务集、seed=20261129和original初始化。

与旧CSV的初始化终局类型、完成WELD/POST进度、下一任务/操作及结束时间一致：10/10。差异逐例保存；不一致者不能宣称复放了同一个历史候选。
在现有CommonBaselineEvaluator观察回调中，仅保留完成进度最高失败路线。方向按同一个tcp_select_directions确定性重建；保留原terminal_failure。没有独立认证，也未额外重跑一次该贪心候选。

|方法|可行恢复数量|
|---|---:|
|原始贪心派工|0|
|仅改变操作提交顺序的有限回溯|0|
|回溯未解决后，改变路线的定向局部恢复（额外）|2|
|最终仍未恢复|8|

回溯预算耗尽：10；提交顺序分支穷尽：0；确认初始TCP冲突并跳过：0。
定向候选共尝试57次，新增原生派工57次；缓存命中0次。恢复分布：Insertion 1、Move 1、Swap 0。
搜索节点定义为“根节点或一个替代派工决策之后，按贪心运行到完成/死锁的一次分支尝试”；单条候选最多64节点。一次分支中的正常操作提交不单独计节点，否则数百个操作的路线无法在64节点内走完根分支。
回溯复用原tcp_earliest_start（含tcp_forbidden与原地WAIT检查）、tcp_conflict、参数、操作模板及初始位置检查。以原贪心优先级尝试，死锁后从最近有其他机器人可提交的决策回退；不搜索等待姿态、方向或额外延迟。默认tcp_dispatch_templates未改动。
定向恢复最多8个完整候选：阻塞任务向后插入1–3位、合资格机器人Move（先同轨）、双方合资格Swap。三类按固定顺序交错尝试，无IAFGI风险权重。使用既有完整候选缓存和原贪心内核，曾评价的相同候选直接取缓存；成功即停。
原子覆盖、固定切分和归属资格均由现有canonicalize/block_map处理。原始失败任务数是terminal_failure.remaining_tasks的合并路线任务数，CSV同时列出原子任务数，不混为一谈。

|layout_id|原始剩余任务|重建一致|回溯结果|节点|定向尝试|最终恢复方式|
|---|---:|---:|---|---:|---:|---|
|scale_train_0706|9|1|BACKTRACK_LIMIT|64|5|未恢复|
|scale_train_1298|7|1|BACKTRACK_LIMIT|64|7|未恢复|
|scale_train_0254|22|1|BACKTRACK_LIMIT|64|7|未恢复|
|scale_train_2482|8|1|BACKTRACK_LIMIT|64|5|未恢复|
|scale_train_0345|21|1|BACKTRACK_LIMIT|64|8|未恢复|
|scale_train_1053|17|1|BACKTRACK_LIMIT|64|5|未恢复|
|scale_train_1559|8|1|BACKTRACK_LIMIT|64|8|未恢复|
|scale_train_1073|24|1|BACKTRACK_LIMIT|64|8|未恢复|
|scale_train_1730|5|1|BACKTRACK_LIMIT|64|1|route_insertion|
|scale_train_2078|1|1|BACKTRACK_LIMIT|64|3|route_move|

本10例在64分支预算内没有发现仅改变提交顺序的恢复实例；不能据此证明其他提交顺序或物理方案不存在。
定向路线调整额外恢复2例，表明任务分配/排序是可操作的改进方向。
BACKTRACK_LIMIT仅表示预算耗尽；分支穷尽仅针对固定方向、最早安全开始和提交顺序空间，两者都不称为物理无解。
当前64分支预算恢复0/10，没有证据支持将该回溯策略引入正式默认调度器；仅保留可选诊断入口。
WAG优先围绕真实阻塞任务改进路线排序与任务归属：本次Insertion与Move均有成功例。当前数据没有证明贪心提交顺序是主要瓶颈，也没有证明纯净距是主因。间距敏感性与局部路线恢复共同表明密度/任务规模和分配排序都值得关注，但不能定量归因于两者的相对贡献。
本次到此结束，不运行完整500轮VNS、1000组实验、IAFGI复验、HGA、GNN或训练。

两个实际恢复例保留原0.3m几何与原贪心调度器：

- `scale_train_1730`：R1的阻塞WELD任务`P16-W01-S01::seg_000`从路线第6项移至第7项，即向后插入1位，恢复成功；任务归属不变。
- `scale_train_2078`：先尝试同轨Move与Swap失败，随后把合资格的阻塞任务`P07-W02-S01::job_002_008`从R2移至R0成功。R0按既有规则与连续同源原子任务合并为`job_002_012`，没有重新切分或修改原子焊缝几何。

本次8项针对性测试全部通过：默认贪心不变且有限回溯确能恢复构造例；初始TCP冲突直接失败；预算耗尽与分支穷尽区分；操作数超过64时节点预算语义正确；原始WAG失败路线捕获不增加派工；候选缓存复用；Insertion/Move/Swap保持原子覆盖、固定归属及资格；固定X子任务归属受保护。

修改既有文件：`src/mrta_reference/tcp_scheduler.py`（仅新增可选诊断入口，原贪心函数体逐字不变）、`src/mrta_baselines/common.py`、`src/mrta_baselines/wag_vns.py`、`tests/test_scheduler_equivalence.py`、`tests/test_wag_baseline.py`。唯一新增源码为`scripts/run_spacing_deadlock_experiment.py`；另新增已批准的5个数据/结果文件。所有新增文件小于1MB，原始数据和历史结果未覆盖；HGA、科学配置、几何、固定切分及原排样生成源码均未改动。
