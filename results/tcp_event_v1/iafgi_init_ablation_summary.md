# IAFGI 初始化消融：WAG 50例 / HGA 10例

按用户最终确认，仅新执行IAFGI-WAG 50次、IAFGI-HGA 10次，共60次。原始初始化组读取已有global_init_validation结果，不重跑原算法或后续GA/VNS。

统一PAIR_SEED=20261129，TCP_SCIENTIFIC_CONFIG_V1、TCP_SCOPE_V1及既有原生调度器。WAG沿用十层各5例，HGA沿用此前每层1例的10例子集；二者均含train_15。

## 四组结果

|算法|初始化模式|样本数|可行数/率|派工死锁数/率|初始TCP冲突数|有记录Cmax数|平均初始Cmax(s)|中位初始Cmax(s)|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|wag_vns|original|50|12/50 (24.0%)|38/50 (76.0%)|0|0|未记录|未记录|
|wag_vns|iafgi|50|9/50 (18.0%)|41/50 (82.0%)|0|9|6078.061130|5916.358418|
|hga|original|10|0/10 (0.0%)|10/10 (100.0%)|0|0|无可行初解|无可行初解|
|hga|iafgi|10|7/10 (70.0%)|3/10 (30.0%)|0|7|10072.322568|10511.552507|

原始组依据旧CSV的tcp_diagnostics.initialization_feasible与initialization分阶段计数。不能使用全程terminal_failure代替初始终局：它可能来自后续搜索。现有科学配置SETUP>0，初始冲突没有操作；初始化中存在dispatch_deadlock时，其部分操作会在原终局排序中优先于零操作初始冲突，因此按初始化阶段计数可还原失败类型。
原始WAG有12例可行初解，但旧CSV未保存其初始Cmax，故有效记录数为0，不是可行数为0。原始HGA初始可行数为0，Cmax本来就不存在。未将旧最终Cmax冒充初始Cmax；本轮不能计算原始/IAFGI配对初始Cmax差值，也不能断言初始Cmax改善或恶化。

## 实现范围

- original仍为默认；initialization_only默认False。原始构造、GA、VNS、M1-M6及路线目标均保留。仅显式iafgi启用下述逻辑。
- HGA：动态统计静态资格与合并后的合法插入位置数，按MRV选任务；所有合法插入方向保留有限代价。排序使用路线最大代价、0.25倍代价增量及TCP软风险；风险复用既有连续tcp_conflict的单位时间运动和initial_pair_conflict，不是新硬约束。
- HGA：只保存最近2个分配决策、每步最多4个回退备选；每次构造最多4次结构回退。完整初解派工失败后最多再试2个回退完整候选，不对部分插入调度，不永久屏蔽失败的任务/机器人组合。保持20个个体，调用原workspace.repair与原VND，每个个体仍只做原有一次VND。
- WAG：保留原分轨、联合负载边界和最多25个合法偏移；只用资格/固定归属作为硬筛选，柔性归属及边界候选以负载加单位时间TCP运动软风险排序。保留Nearest Addition、Farthest Insertion、2-opt、Factorial及原路线组合。
- WAG：仅在整个初始化集合没有可行解且终局为dispatch_deadlock时，根据terminal_failure.next_tasks与对应完整候选，最多尝试4个定向Move/Swap分配。固定X子任务、保留任务及资格均受保护；修复后仍走原路线构造和原生评价。
- 只在显式初始化路径用CommonBaselineEvaluator复用同一完整候选的原生数组，缓存包含切分、实际TCP几何、处理时长、参数和方向。失败轨迹只从已有返回中取证；没有独立认证或结束后第二次调度。
- 初始化单独运行在进入GA/VNS之前返回，iterations=0。原生计数输出到控制台；CSV只保留本次要求的8个字段。初始化耗时包含工作区构造、VND/路线改进及进程内首次Numba编译。

## 配对可行性变化与判断

- wag_vns：可行率变化-6.0个百分点；派工死锁率变化+6.0个百分点。没有可行率净改善，目前不建议纳入正式主对照。
  新增可行：scale_train_2078, scale_train_0355。转为失败：scale_train_2921, scale_train_0363, scale_train_2589, scale_train_1813, scale_train_1078。
- hga：可行率变化+70.0个百分点；派工死锁率变化-70.0个百分点。可行率提高，值得作为单列增强初始化组继续研究，原始文献对照及默认行为保留。
  新增可行：train_15, scale_train_1616, scale_train_2963, scale_train_2153, scale_train_2157, scale_train_2291, scale_train_0511。转为失败：无。

初始Cmax质量结论受原始记录缺失限制。可行集合改变时，各组可行子集均值也不能充当配对改善值；仅据真实初始可行率和派工死锁率评价本轮可行性收益。没有修改物理模型、切分、科学参数或共享调度器，也没有扩展到其他实验。

## 本次验证与文件

12项IAFGI必要测试、5项连续干涉/原地WAIT/原生结果复用回归测试全部通过。覆盖默认original兼容、原子覆盖和资格、软风险不硬屏蔽、有限回退终止、保留HGA种群VND、初始化不进入GA/VNS及重复完整候选不重复派工。

新CSV共60条唯一记录（WAG 50、HGA 10），均为iafgi、seed=20261129，无ERROR。每次初始化的iterations=0、termination_reason=INITIALIZATION_ONLY、certifier_calls=0；HGA每例保留20个初始个体的VND。失败记录Cmax留空。

WAG单例初始化耗时中位数1.321秒，范围0.650–29.063秒；HGA中位数3.099秒，范围2.412–70.592秒。各3个新进程的首次Numba编译计入对应首例，不能把这些冷启动时间视为纯内核耗时。逐例时间在CSV中。

修改既有文件：`src/mrta_baselines/hga.py`、`src/mrta_baselines/wag_vns.py`、`src/mrta_baselines/common.py`、`scripts/run_fixed_taskset_experiment.py`、`tests/test_hga_baseline.py`、`tests/test_wag_baseline.py`、`tests/test_baseline_common.py`。

仅新增已获批准的本CSV与本汇总，均小于10KB。TCP调度器、模型、scope、几何和固定任务生成源码，以及原始CSV和输入数据的大小与修改时间均未变化。
