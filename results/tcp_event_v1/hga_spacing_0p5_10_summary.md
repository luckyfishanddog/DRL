# HGA 0.3m / 0.5m间距：原10例完整预算配对实验

仅使用global_init_validation/hga_10.csv中的10个layout_id，按原geometry_seed匹配已有0.5m JSONL。原0.3m HGA、WAG以及排样均未重跑/重新生成。
原样使用mu=20、lambda_size=10、alpha=20、max_iterations=200000、initialization_reference_limit=20、pattern_mutation_probability=0.15、EXPLICIT、ROUTE_CYCLE；VND没有额外上限。seed=20261129，original初始化，initialization_only=False，certify=False，time_limit=inf，checkpoints=()。
统一TCP_SCIENTIFIC_CONFIG_V1 / TCP_SCOPE_V1、现有FixedTaskset、机器人资格、切分和NATIVE_TCP_OPERATION_EVENT_V1；直接调用原run_adapted_hga，不使用IAFGI或诊断回溯，不增加认证或结束后的第二次派工。

|指标|HGA 0.3m历史|HGA 0.5m|
|---|---:|---:|
|排样数量|10|10|
|平均小组立数量|23.100000|18.000000|
|平均母焊缝数量|80.300000|76.400000|
|平均原子任务数量|162.300000|135.200000|
|平均焊缝总长度(m)|174.787242|149.902135|
|平均实际最小净距(m)|0.300000|0.500000|
|初始化可行数量|0|0|
|最终死锁数量|3|0|
|最终可行数量/率|7/10 (70.0%)|10/10 (100.0%)|
|完成200000次有效子代的样本数|10|10|
|累计实际运行时间(s，含各进程首次编译)|8654.562|6683.181|

配对变化：0.3m失败→0.5m成功 3；0.3m成功→0.5m失败 0；均成功 7；均失败 0。
新增成功：scale_train_2291, train_15, scale_train_0734；转为失败：无。

|阶段TCP统计（候选次数）|0.3m历史|0.5m|
|---|---:|---:|
|initialization 原生评价|400|400|
|initialization 初始TCP冲突|173|160|
|initialization 派工死锁|227|240|
|initialization 可行评价|0|0|
|initialization 数值失败|0|0|
|search 原生评价|2000000|2000000|
|search 初始TCP冲突|871122|865774|
|search 派工死锁|795954|651630|
|search 可行评价|332924|482596|
|search 数值失败|0|0|

最终可行率变化+30.0个百分点；平均原子任务数量变化-16.70%。
初始化失败但随后进化找到可行解：0.3m为7例，0.5m为10例。
逐例原子任务数：减少9例，增加1例，不变0例。
新增成功样本的原子任务数：scale_train_2291: 178→144; train_15: 139→143; scale_train_0734: 152→111。
本10例中0.5m提高了HGA最终可行率。
两种间距同时改变组立数量、型号组成、焊缝和原子任务规模；任务规模下降与可行率变化只能作配对描述，不能证明改善主要来自净距本身或定量分离任务数量的贡献。
“最终死锁”仅指完整预算后仍没有可行方案且终局原因为dispatch_deadlock；已找到可行解的样本即使搜索中出现大量失败候选，也不计为最终死锁。完整预算未找到可行解不等于物理无解。

|layout_id|0.3m最终|0.5m初始可行|0.5m最终|有效迭代|0.3m原子数|0.5m原子数|0.5m运行秒|
|---|---|---:|---|---:|---:|---:|---:|
|train_15|NO_FEASIBLE_AFTER_FULL_BUDGET|0|FEASIBLE|200000|139|143|571.615|
|scale_train_2062|FEASIBLE|0|FEASIBLE|200000|146|137|776.981|
|scale_train_0734|NO_FEASIBLE_AFTER_FULL_BUDGET|0|FEASIBLE|200000|152|111|699.077|
|scale_train_1616|FEASIBLE|0|FEASIBLE|200000|156|152|921.725|
|scale_train_2963|FEASIBLE|0|FEASIBLE|200000|160|153|741.773|
|scale_train_2153|FEASIBLE|0|FEASIBLE|200000|164|130|380.429|
|scale_train_2157|FEASIBLE|0|FEASIBLE|200000|168|137|525.354|
|scale_train_2831|FEASIBLE|0|FEASIBLE|200000|172|124|819.929|
|scale_train_2291|NO_FEASIBLE_AFTER_FULL_BUDGET|0|FEASIBLE|200000|178|144|493.697|
|scale_train_0511|FEASIBLE|0|FEASIBLE|200000|188|121|752.602|

同10个样本的既有WAG初始化可行数为4→4，变化+0.0个百分点；HGA完整预算最终可行数为7→10，变化+30.0个百分点。
本样本中HGA最终指标变化幅度大于WAG初始化，数据不支持“HGA对间距更加不敏感”。
WAG比较的是初始化，HGA比较的是200000次进化后的最终结果，两者阶段与计算预算不同；只能描述本样本的表观间距敏感性，不能据此证明某算法普遍更稳健。原50例WAG初始化24%→38%也不与这10例直接混用。

0.5m完整预算后仍有0例派工死锁；搜索阶段的失败候选数量另见上表，不与最终失败排样数混淆。
每例运行时间为原HGA返回的实际时间，包含工作区构造及进程首次Numba编译；最多3个单线程进程并行，因此累计单例时间不是整批墙钟时间。未记录或比较Cmax。本次仅执行上述10例，不扩展到其他实验。

本次仅修改既有`scripts/run_spacing_deadlock_experiment.py`（新增显式`--stage hga-spacing`入口，原默认阶段不自动运行HGA）与`tests/test_baseline_common.py`。3项必要测试通过，覆盖原参数/完整预算传递、阶段统计及最终死锁区分、10例geometry_seed匹配、未完成预算不能冒充完成。

结果CSV共10条唯一记录，累计2000000次有效子代、2000400次协调评价，全部ITERATION_LIMIT，无ERROR或数值失败。逐例初始/搜索TCP计数之和、geometry_seed及任务数量均已核对。HGA、WAG、TCP调度器、科学参数、切分代码和原数据/历史结果的文件大小及修改时间均未变化。仅新增已批准的CSV和本汇总，均小于10KB。
