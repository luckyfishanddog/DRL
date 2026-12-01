# 双滑轨四机器人焊缝分配与排序

当前研究路线：**固定拆分 → 四机器人任务分配 → 连续原子任务合并 → 焊缝排序及方向 → 调度评价**。

| 方法 | 定位 |
|---|---|
| Adapted-WAG+VNS | 独立文献对照组，保留既有210次旧口径正式结果 |
| Adapted-HGA | 独立文献对照组，保留既有210次旧口径正式结果 |
| GNN-VNS-BR | 本项目方法：监督学习的GNN候选排序与变邻域瓶颈重构 |
| MILP + Gurobi | 固定任务域内联合分配、合并、排序、方向与全局连续时间 TCP 协调的精确对照 |

主方法使用GNN监督学习排序，结合固定任务域上的瓶颈重构与原生调度评价。

## Gurobi 连续时间 MILP

可选依赖安装：`python -m pip install -e ".[exact]"`。在 DRL 中运行
`D:\pybullet_test\.venv\Scripts\python.exe -B scripts/run_exact_milp.py --time-limit 600 --threads 4 --mip-gap 0`。
`--dry-run` 只从既有 TRAIN 原父几何选择实例、按当前 `[5,7]` 共享带重新调用 `generate_taskset()`，不创建数据。
默认优先选择8–20个原子任务的完整排样，否则选择最小完整排样；不会运行其他排样或启发式算法。

模型以连续原子区间和方向为节点，用精确覆盖及相邻同归属区间互斥强制最大连续合并；有向弧决定四条开放路线。
SETUP、WELD、POST、MOVE 开始时间共同优化，正焊接时长排除子回路。
同一个 Gurobi 模型通过约束生成加入 `tcp_forbidden()` 的完整禁区析取，所有决策始终保持可变，未枚举分配或排列。
起点占用 `[到达,WELD开始]` 和终点占用 `[WELD结束,离开]` 覆盖 SETUP、POST 和全部 WAIT；首任务从0部署、末 POST 后释放、空路线不占用。
未通过连续安全分离的松弛 incumbent 不作为可行解返回；中间 BestBound 是带所报告数值时间分离量的 MILP 下界。
连续冲突由 `tcp_conflict()` 判定，禁区投影两端加微小时间分离量（输出 `temporal_clearance`），防止求解器可行性容差和端点舍入留下碰撞；空间阈值及其 epsilon 使用原配置。
`OPTIMAL` 和 BestBound 对应该数值分离模型；原始严格开边界可能只有下确界，不能把带正时间分离量的界无条件作为原始严格集合的数学下界。
结果策略标记为 `GUROBI_GLOBAL_CONTINUOUS_TCP_MILP`，不冒充原生贪心调度，不调用原生评价器覆盖时间表。

只写 `results/tcp_event_v1/exact_milp/<layout_id>.csv` 和 `.json`，每份小于100MB、拒绝覆盖；需要再次运行时显式选择 `--output-stem`。
JSON 包括求解状态、证明最优标记、Cmax、BestBound、MIPGap、Gurobi运行时间，以及有解时的原子归属、合并作业、路线、方向和含WAIT的操作表。
缺少 Gurobi、许可证错误和模型规模限制会如实记录，不切换其他求解器。

2026-12-01 首轮真实排样使用当前 TRAIN 中最小完整实例 `scale_train_1103`（101条父焊缝、107个当前原子任务；不存在8–20原子任务的实例）。
指定虚拟环境已安装 `gurobipy 14.0.0`，微型联合求解与针对性测试实际运行通过。
真实模型含135973个变量、72283条线性约束、198752条Indicator约束，调用Gurobi时遇到 `10010: Model too large for size-limited license`。
因此未产生真实实例的可行解、Cmax、BestBound或MIPGap，也未证明最优或不可行；卡在许可证规模检查，尚未进入MIP搜索。
本次建模耗时5.289秒，建模至错误返回墙钟5.631秒，Gurobi优化时间0秒。需要支持该模型规模的有效许可证才能继续这一个实例。

## 全局初始化修正验证

### 可选 HGA-FBR 初始化（2026-12-02）

`run_adapted_hga(..., fixed_taskset=ts, init_mode='fbr', initialization_only=True)`
保留原随机任务顺序、现有 HGA 路线代价、固定原子合并及原 VND。
`init_mode='original'` 仍为默认值，`tcp_gi` 保持原有语义。
FBR 每步最多保留3个不同机器人/位置/合并作业结构，双方向不重复占结构名额；
仅当实际首任务改变时，用原 `initial_pair_conflict()` 检查最多16个首任务方向组合。
最近两步的路线及方向使用三个循环快照保存，单个体最多6次额外结构尝试。
筛选失败时保留最远进展并补齐所有任务，明确记录筛选耗尽，完整可行性仍以原生TCP为准。
插入阶段不调用完整TCP；完整构造失败时，仅依据本个体返回的操作及 `next_tasks`，
对最多两条阻塞任务提出一次重插入候选，最多增加一次完整原生TCP调用。
修复候选的局部连续碰撞投影只用于排序，不作为可行性证明；不改调度器、M1–M6或方向优化器。

论文第3.2.1节采用随机选择、最短路线的最小增量插入，然后局部搜索；没有有限回退，
其模型假设避碰耗时可忽略。FBR是当前TCP安全约束下的有界适配。
为单独检验约束处理，FBR保留本项目固定任务初始化既有 `shortest=False` 代价排序，
没有同时改回文献的最短路线排序。

使用指定解释器，在DRL目录运行：
`D:\pybullet_test\.venv\Scripts\python.exe -B -u -X utf8 scripts/run_hga_tcp_gi_k2_100.py --stage fbr-pilot --save`。
此入口只从已保存500例中按十个规模层各取4例，在同机、同种子20261129下对照original和FBR，
每例20个体及其原有无上限VND，不进入子代；JIT单独预热，分开记录构造后、有限修复后和VND后结果。
仅保存已获用户同意的 `results/tcp_event_v1/hga_init_fbr_pilot_40/` 下
`results.csv`、`summary.md`、`layout_selection.csv`、`failures.jsonl` 四个小文件。
去掉 `--save` 仅输出到终端。实际结果及是否值得扩大实验见该目录的 `summary.md`。

WAG 对柔性任务分别试放上下轨，每次联合枚举两条轨道的合法 X 边界，以四机器人最大处理负载为主目标、负载平方和为次目标；固定 X 子任务和 LNS 保留任务计入固定负载。最优边界周围仍按原顺序生成最多25个偏移方案，LNS 使用同一分配器。HGA 固定任务集的实际初始化插入改用 `shortest=False`，保持 `ROUTE_CYCLE`、显式方向及原遗传/局部搜索机制。共享 TCP 调度器保持原样。

`CommonBaselineEvaluator` 保留 `first_failure`，另从已返回的操作中选择 `terminal_failure`：按 POST 完成数、完成比例、最大已执行结束时间依次比较，完全相同时保留首次记录，不增加调度调用。

在 DRL 下设置 `MRTA_SCIENCE_VERSION=tcp_event_v1`，依次运行 `python -B -u -X utf8 scripts/run_fixed_taskset_experiment.py global-init-validation --method wag_vns --workers 4` 和 `python -B -u -X utf8 scripts/run_fixed_taskset_experiment.py global-init-validation --method hga --workers 3`。入口在既有配对1000个 TRAIN 的十个任务数量组内确定性抽取50/10个排样，保留 `train_15`，统一种子20261129；WAG500轮、HGA200000次有效子代，无时间上限。结果逐例追加到 `results/tcp_event_v1/global_init_validation/wag_vns_50.csv`、`hga_10.csv`，重启跳过本目录已完整结束的记录；`--check-only`只读查看选择及结果。修正前的千例结果不覆盖，也不作为本次修正后的运行结果复用。

2026-11-29 实际验证已完成，解释器为 `D:\pybullet_test\.venv\Scripts\python.exe`，每个进程 Numba 单线程，WAG/HGA 分批运行。指定的三个基线测试文件共238项通过，调度器回归20项通过，无跳过；同时修正了旧测试中已退役 ALNS 动态拆分、缺失 TCP 科学参数/计数字段，以及原生/Python 操作标识和历史失败分类的过时断言，没有修改共享调度器。

| 指标 | WAG+VNS | HGA |
|---|---:|---:|
| 验证排样数 | 50 | 10 |
| 可行排样数 / 可行率 | 12 / 24% | 7 / 70% |
| 实际完成规定迭代数 | 12例×500轮 | 10例×200000次有效子代 |
| 初始化未获可行解 | 38 | 10 |
| 无可行解排样数 | 38 | 3 |
| 失败样本终局 dispatch_deadlock | 38 | 3 |
| 失败样本终局 initial_tcp_conflict | 0 | 0 |
| 运行未完成 / ERROR / numeric_failure | 0 / 0 / 0 | 0 / 0 / 0 |
| 可行子集平均 Cmax（秒） | 5609.142 | 9801.563 |
| 全样本中位运行时间（秒） | 0.819 | 810.484 |
| 完成规定迭代者中位运行时间（秒） | 100.819 | 810.484 |
| 协调评价总次数 | 157438 | 2000400 |
| 初始化评价总次数 | 31921 | 400 |
| 逐例运行时间之和（秒，非并行墙钟） | 1366.574 | 8654.562 |

WAG 的38例均以 `INITIALIZATION_FAILED`、0轮结束，不能解释为500轮搜索失败，其低中位运行时间也主要反映初始化即终止。HGA 的10例初始化均未得到可行解，随后7例在搜索中恢复可行；另3例均为 `NO_FEASIBLE_AFTER_FULL_BUDGET`，并非超时。所有结果均为既有原生评价器的输出，未增加独立认证或最终重调度；诊断观察计数与协调评价总次数完全相等。Cmax均值只取各自可行子集，两个算法的样本数与可行子集不同。

WAG 的38个终局失败候选均为 code=2，已完成合并作业比例为78.89%–99.22%，余下1–24项；首次失败中5例为初始TCP冲突，但最深入的失败已推进到后续派工停滞。例如 `scale_train_0355` 完成100/113项，R2下一步MOVE；`scale_train_0739` 完成115/117项，R2下一步POST。完整逐例 WELD/POST计数、后续任务/操作和已执行结束时间均保存在CSV的 `tcp_diagnostics.terminal_failure` 中。

HGA 剩余失败均在search阶段选中终局 code=2：

| 排样 | POST完成 / 合并作业总数 | 余下 | 终局下一步 | 运行秒数 | 同例本次WAG可行Cmax |
|---|---:|---:|---|---:|---:|
| scale_train_2291 | 86 / 90 | 4 | R1 WELD | 1252.925 | 5364.353 |
| train_15 | 55 / 57 | 2 | R2 MOVE | 757.819 | 4419.564 |
| scale_train_0734 | 96 / 100 | 4 | R0 WELD | 1452.342 | 5600.151 |

三例搜索阶段的200000次评价分别为：`scale_train_2291` 初始冲突99902、派工停滞100098；`train_15` 初始冲突111494、派工停滞88506；`scale_train_0734` 初始冲突112482、派工停滞87518。它们在同一TCP配置与调度器下均已有本次WAG可行结果，因此HGA未找到解不能解释为物理不可行，也不构成直接修改共享调度器实现或约束的证据。

读取原有同例、同种子的完整结果对照（没有重算旧实验）：WAG可行数8→12，新增10例可行、6例转为初始化失败；HGA可行数6→7，新增 `scale_train_2963`、`scale_train_2062`，`scale_train_2291` 转为完整预算后无解。初始化修正未普遍消除TCP派工停滞。旧千例CSV与 `tcp_scheduler.py` 的长度和修改时间均保持原样。新增结果只有上述两份已批准CSV，分别638186、236994字节，均远低于100MB；科学配置、scope、policy及方法ID沿用既有身份。本次验证到此结束，不启动完整数据集、多种子或训练实验。

## 当前实验：TCP事件调度下的1000排样配对基线

使用已有3000个TRAIN，按当前固定原子任务数排序后分成10组，每组确定性选择100个；包含已完成的`train_15`。WAG与HGA使用相同1000排样和首轮种子20261129。仅复用`results/tcp_event_v1/fixed_euclidean_split/`内匹配当前配置的完整结果，旧`native_priority`教师不参与。当前已纳入两条`train_15`历史记录，完整实验由离线HPC运行；实际进度、原因计数、规模分组、换种子和配对Cmax统一更新到[唯一实验汇总](docs/TCP_EVENT_V1_SCALE1000_BASELINES.md)。

在HPC迁移包根目录执行`commands\06_run_scale1000_baselines.cmd`。先完成WAG的20个分层先行排样，再根据实际峰值内存选择最多56个单线程进程完成其余980个；随后按相同步骤运行HGA。先行20个包含已复用的`train_15`，计入正式1000个。进程数受CPU数量及可用内存约束，资源允许时使用56进程。WAG保持500轮，HGA保持200000次，无时间上限、无独立认证，不改变文献算法。

两种方法的首轮完成后，仅对WAG初始化失败的排样增加种子20261130、20261131；HGA从首轮失败中分层选最多30个，每个增加上述两个完整预算种子。重复结果单列，不替代首轮；若失败不足30个则全部选择，某规模组不足3个则向其他组补足。

结果写入`results/tcp_event_v1/scale1000_baselines/wag_vns.csv`、`hga.csv`，必要时续写`_002.csv`等，每片严格小于100000000字节。每完成一条就追加并flush；再次执行同一命令只补未完成或ERROR记录。WAG初始化失败以0轮、`INITIALIZATION_FAILED`记录并视为该种子已结束；HGA完整200000次后无解为`NO_FEASIBLE_AFTER_FULL_BUDGET`，不会被当作超时重跑。旧`train_15`的原始CSV保持原样，缺失的阶段细分记为未记录。

可选命令（在迁移包根目录执行）：

```cmd
commands\06_run_scale1000_baselines.cmd --check-only
commands\06_run_scale1000_baselines.cmd --phase pilot
commands\06_run_scale1000_baselines.cmd --phase first
commands\06_run_scale1000_baselines.cmd --phase repeat
commands\06_run_scale1000_baselines.cmd --phase summary
```

`--check-only`只读取既有TRAIN并打印1000/20的选择，不运行求解或写结果。`--phase pilot`只完成各方法20个先行排样，`first`完成首轮，`repeat`要求对应方法首轮已齐，`summary`只更新汇总。默认`all`自动完成全部阶段；按Ctrl+C可中断，重新执行恢复，正在求解但尚未落盘的单个排样需重算。此前的`scale3000-teachers`及02/03教师CMD不用于本次实验。

2026-11-29：正式 GNN、WAG+VNS、HGA 入口在正确性和测速验收后，默认升级为 `tcp_event_v1`：`TCP_SCIENTIFIC_CONFIG_V1` / `TCP_SCOPE_V1` / `NATIVE_TCP_OPERATION_EVENT_V1`。同轨仅保持 TCP 纵向间距 SD=3.5m，对轨冲突为 `abs(dx)<=3.0 AND abs(dy)<3.0`；采用连续时间、操作级最早安全开始派工，WAIT 原地保持 TCP。Python reference 继续只作 oracle。

Y 共享带改为 `[5,7]`：能整条分配就不做 Y 拆分，否则选带内最接近等长的切点，使最短子焊缝最长；先 Y、后原长段拆分，其他切分规则不变。新任务域由原父几何在内存重建。新结果/未来新训练目标分别使用 `results/tcp_event_v1/` 和 `models/tcp_event_v1/`；旧数据和权重保留。旧实验入口设置 `MRTA_SCIENCE_VERSION=native_priority` 复现，底层 `ScientificConfig()` 仍保留历史默认。

本次有79项不同的针对性测试通过，3000候选 Python/Numba 状态和完整轨迹零差异；新内核中位0.376ms、P95 0.574ms。历史11例重建恢复0例，60秒对照仅WAG的train_15返回独立认证可行解；不声称算法质量提升。完整审查、数学语义、文件清单、逐例复放、分组测速与实际限制见[升级报告](docs/UNIFIED_NATIVE_CMAX_REPORT.md)及[原始测量](results/tcp_event_v1/upgrade_report.json)。

## 固定任务域与调度

[src/mrta_reference/fixed_taskset.py](src/mrta_reference/fixed_taskset.py)是唯一切分来源。先按整条父焊缝的轨道可达性确定责任区域，无法由单侧承担时在共享带固定切分；区域段欧氏长度L>5m时使用n=ceil(L)-1等分，新生成子段严格大于1m。优化过程中不增删或移动切分点。

以固定原子任务确定机器人归属；同父焊缝中由同机器人承担的连续原子任务，在排序与评价前强制合并为实际作业。排序和方向作用于这些合并作业。TRAIN/VALIDATION/TEST仍为40/10/20个原排样；新 `[5,7]` 域分别有6418/1669/3200个原子任务，旧 `[5.5,6.5]` 域的6446/1671/3201个原子任务记录保留。

当前正式评价统一使用Numba `tcp_event_arrays()` 操作级内核。公共 `native_schedule()` 与WAG/HGA/GNN数组路径按同一完整科学配置选择该内核，历史配置经 `_priority_arrays()` 转到保留的 `_legacy_priority_arrays()`。WAG/HGA复用已选中的ScheduleResult，GNN最终封装已保存的数组，不再重复调度。可行方案的Cmax为四台机器人实际完工时间的最大值，等待时间计入完工时间。

B32正式入口、bounded/limited-discrepancy恢复及其预算和状态字段已删除。旧同轨双优先级和跨轨直接拒绝保留在历史policy；新policy按操作事件计算安全开始时刻，不引入等待姿态或回溯。准备/处理时间及连续原子合并规则保持不变。DEADLOCK只表示当前确定性规则未完成派工，不证明物理上绝对不可行。通用Python参考调度器仅供独立几何工具、exact/oracle诊断和测试。

## GNN-VNS-BR

[算法](src/mrta_search/gnn_vns_br.py)独立执行贪心初始化和搜索，不调用WAG/HGA求解器、种群进化或完整VND。由实际快速调度的四机器人完工时间确定瓶颈；尚未找到原生可行派工的初始状态仅使用路线代价辅助寻求可行状态。

图包含`FixedTaskset.tasks`中的全部固定原子任务和四个机器人节点。搜索和调度仍作用于强制合并后的实际作业，通过固定原子映射将源作业、目标作业及M1被迁移的端部原子映射到图中，动作评分对相应原子嵌入作均值聚合。

| 节点类型 | 12维输入，按列顺序 |
|---|---|
| 焊缝任务 | is_task_node、is_robot_node、start_x、start_y、end_x、end_y、length、u_start、u_end、is_assigned、route_position、direction |
| 机器人 | is_task_node、is_robot_node、R1、R2、R3、R4、tcp_x、tcp_y、processing_load、empty_time、completion、waiting_time |

两类节点分别使用12→64输入投影，共享两层64维、4头关系感知GAT。关系类型独立于连续边属性，固定为self、task_robot、parent_next、parent_prev、route_next、route_prev、space_neighbor七种；边属性统一为4维：task_robot为`[eligible, owner, T_start, T_end]`，route为`[0, 0, T_empty, 0]`，space_neighbor为`[T00, T01, T10, T11]`，其他边填零。空间近邻保持K=4，反向转移分别计算。

坐标按固定20m×12m平台归一化至[-1,1]，长度除以固定24m，u区间和路线位置保留[0,1]，二值及One-hot不作连续归一化。全部时间特征采用仅由TRAIN计算的全局固定`T_ref`，当前3000个TRAIN的参考值为6193.805663528889秒；配置随新checkpoint保存，训练与推理共用，不使用随排样变化的workspace.scale。空走采用当前二维平面匀速模型；MOVE和WAIT统计来自已保存的原生调度操作，不追加调度调用。

`feedback_valid`是对应四个机器人的布尔向量。FEASIBLE保留完整调度反馈；DEADLOCK、INFEASIBLE、NUMERIC_FAILURE将empty_time、completion、waiting_time清零，processing_load保留。GAT将一个轻量的True/False嵌入加入机器人隐藏表示，使无效反馈与有效的零等待能够区分；节点输入仍为12维。

GNN和ActionMLP共用以下16维动作描述，顺序固定：`M1, M2, M3, M4, M5, M6, source_processing_delta, target_processing_delta, source_empty_delta, target_empty_delta, route_peak_delta, source_job_fraction, flip, portion_none, portion_start, portion_end`。时间变化量除以同一T_ref；route_peak_delta是最大路线代理代价的变化，不能当成实际协调Cmax变化。统一候选动作评分头结合源/目标作业、源/目标机器人嵌入及动作描述，输出完整联合动作的标量分数，不设置独立机器人分配预测头。

候选按邻域、目标机器人、锚点分配有限预算，取消随机截断和按局部代价淘汰半数候选。GNN对M1–M6统一评分，每个邻域最多3个候选进入原生评价，再从全部六邻域选择实际Cmax最小的可行改善。方向随动作处理，有限扰动始终保留全局可行最优。

M1也可沿已有原子边界迁移合并作业的端部原子，再按新归属强制合并，避免把长作业永久锁成不可调整的分配单位。若M5/M6没有可行扰动，有限扰动预算可用于GNN引导的M1/M2；不会增加切分点或接受不可行方案。

监督状态复用具有有效native_cmax_s、完整solution和正常终止状态的已保存TRAIN WAG/HGA教师路线、独立贪心初始化及少量合法扰动；恢复教师路线后仍由同一原生内核生成标签，不使用历史其他Cmax字段替代native_cmax_s，不重新运行基线。训练和推理共用候选与图构造逻辑，alpha=8、anchors=12、每邻域最多40候选、每状态最多256对比较。Pairwise Ranking只按真实原生Cmax比较FEASIBLE方案，失败状态之间不构造虚假Cmax优劣，NUMERIC_FAILURE不生成排序对；标签只在内存中生成。内部留出按完整TRAIN layout划分，不将同一排样的状态拆到两侧。

此前40个TRAIN排样训练的边特征模型models/gnn_vns_br_edgeaware.pt及3条Smoke保留；旧23维模型models/gnn_vns_br.pt及其60条VALIDATION结果也保留，三阶段结果分开记录。

历史scale1000模型`models/gnn_vns_br_edgeaware_scale1000.pt`及其旧输入定义和实验记录保留。当前12维节点、4维边、16维动作与历史模型不兼容，不转换或强行加载旧权重。新16维模型的默认路径为`models/gnn_vns_br_atomic_16d.pt`及`models/gnn_vns_br_atomic_16d_scale3000.pt`；Pilot使用独立的`models/gnn_vns_br_atomic_16d_pilot.pt`。已有checkpoint不会被覆盖。

## 数据、结果与执行

平台Excel读取、几何转换与原有哈希校验集中在 `src/mrta_data/platform_instances.py`；workbook/family角色与访问检查集中在 `src/mrta_data/dataset_split.py`。`data/manifests/`采用中性文件名；已保存的身份字段、历史几何路径和哈希保持原样。仓库外`../ppo`仅作为历史几何数据及生成工具的来源，现有算法不调用其中的训练代码。

- 原始排样：`data/weld_layout/{train,validation,test}.jsonl`；scale1000排样：`data/weld_layout/scale1000/`。
- WAG/HGA固定任务入口：[scripts/run_fixed_taskset_experiment.py](scripts/run_fixed_taskset_experiment.py)。
- 当前GNN模型：`models/gnn_vns_br*.pt`；owner-cf仅保留反事实历史证据。
- 固定任务及原始结果：[results/fixed_euclidean_split/](results/fixed_euclidean_split/)，现有3000排样教师：`results/native_priority/scale3000_teachers/`。
- GNN-VNS-BR统一入口：[scripts/run_gnn_vns_br.py](scripts/run_gnn_vns_br.py)。
- 完整实测、配对Cmax变化及失败记录：[现有实验报告](docs/FIXED_EUCLIDEAN_SPLIT_EXPERIMENT.md)。
- 原生Cmax与调度边界：[原生Cmax重构报告](docs/UNIFIED_NATIVE_CMAX_REPORT.md)；动态拆分历史报告仅保存在[归档目录](docs/archive/dynamic_split/)。

准备检查和小规模监督学习使用同一入口；`--layouts`只接受不重复且实际存在的TRAIN排样ID。省略该参数才遍历全部TRAIN，Pilot必须显式指定8个排样，不执行全量训练或VALIDATION/TEST。

```powershell
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/run_gnn_vns_br.py prepare --dataset scale1000
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/run_gnn_vns_br.py train --dataset scale1000 --variant full_gnn --epochs 24 --training-seed 20261126 --layouts train_12 train_04 train_27 train_35 train_36 train_29 train_28 train_14 --weights models/gnn_vns_br_atomic_16d_pilot.pt
```

入口默认使用--dataset scale1000。该路径现有TRAIN/VALIDATION/TEST分别为3000/500/500条，TRAIN包含原始40个排样，不重复计为3040个。逐条读取并通过原generate_taskset转换。Pilot从原始40个TRAIN按固定原子任务数量覆盖低、中、高规模，复用既有教师，不生成排样、不补跑WAG/HGA，也不保存单独Pairwise标签文件。训练结束只报告本轮训练记录并验证checkpoint重新加载，不自动调用validation、test或validation_admission。

历史VALIDATION矩阵为原始10排样×3种子×3模型，以及新100排样×1种子的Full GNN。旧B32终评不能与新原生结果配对。后续原生口径输出路径为results/native_priority/fixed_euclidean_split/与results/native_priority/new_dataset_final/，按数据、排样、种子和模型复用完整记录，包括完整失败记录；本轮未创建这些结果CSV。既有准入判断只读取新口径结果，不将历史B32基线混入比较。

既有WAG/HGA和旧23维VALIDATION不重跑。此前3条TRAIN Smoke仍保存在results/new_dataset_final/gnn_vns_br_edgeaware.csv；历史数据直接查阅旧CSV和既有实验报告。当前summary打印原生路径中的汇总，不重写历史报告。

旧动态拆分搜索入口、专用算法模块、模型、结果和训练数据已经移除；历史报告集中归档，不再作为正式运行入口。旧SA-OI-ALNS、LNS、JRRB及其逐候选评价/统计框架也已删除。固定构造仍需要的联合插入与方向邻域原语已整合进`src/mrta_search/gnn_constructor.py`；方向优化模块继续服务WAG/HGA公共评价和原生调度器。固定模式只通过`generate_taskset()`取得不可变的原子边界，机器人迁移、连续原子合并、焊缝排序、方向和调度优化均不得重新选择父焊缝拆分模式。

当前在线时间包含初始化、GNN推理、原生候选评价和结果封装，最终不再追加B32。离线样本生成和训练时间单列。新增文件均位于DRL分类目录，单文件小于100MB；不生成训练样本副本、额外调度器、hash、manifest或实验身份体系。

## 16维动作监督学习Pilot（本机实测）

已按上面的8排样命令完成full_gnn监督Pilot。所选原子任务数分别为train_12=120、train_04=141、train_27=152、train_35=160、train_36=165、train_29=170、train_28=180、train_14=199。复用WAG和HGA教师各8个（恢复后均为当前原生FEASIBLE），另有8次独立贪心初始化，没有补跑基线或生成排样。

生成48个状态，其中36个有有效Pairwise比较、12个无有效比较；候选标签11231个，FEASIBLE=3902、DEADLOCK=7329、INFEASIBLE=0、NUMERIC_FAILURE=0，有效比较对9216个。候选实际新增原生评价11193次，其余38个标签复用缓存；包含教师与初始化的原生调用合计11259次。标签生成43.37秒，24轮训练11.91秒，程序内离线总耗时63.78秒。

训练排样为train_12、train_14、train_27、train_28、train_35、train_36；内部留出为train_04、train_29，集合无交叉。保持两层64维4头、学习率3e-4、随机种子20261126。24轮均完成，训练损失由0.693014降至0.477017，内部留出损失由0.691408降至0.560897，末轮留出Pairwise准确率67.5781%，selected_epoch=24。所有评分、损失和梯度有限，最大裁剪前梯度范数1.107428。逐轮记录完整保存在checkpoint的learning.full_gnn.history中。

唯一新增文件为[models/gnn_vns_br_atomic_16d_pilot.pt](models/gnn_vns_br_atomic_16d_pilot.pt)，123940字节。已通过当前load_model重新加载，模型全部参数逐张量完全恢复，在已生成的train_12图上输出240个有限评分，节点12维、边4维、动作16维。16项针对性测试及prepare均通过；原数据、旧模型与历史结果保持不变。标签只存内存，未生成额外CSV、日志或报告文件，未运行VALIDATION/TEST、完整GNN-VNS-BR搜索或HPC全量训练。小规模结果用于验证流程，不作为优秀泛化能力的结论。

## scale1000实测结果（历史B32终评）

以下数字属于旧评价口径（原生搜索＋B32终评），原始记录与数值保持不变，不代表当前统一原生口径的性能。本轮没有新的完整算法实验结果。

实际输入1000个不同TRAIN排样，生成2160个状态，其中2074个有效状态、515946个候选标签、530723对排序样本。三个模型共用一次标签，均完成24轮；离线总耗时2412.64秒。

|原始VALIDATION模型|B32可行/运行数|平均Cmax(s)|中位Cmax(s)|中位在线(s)|
|---|---:|---:|---:|---:|
|full_gnn|25/30|5855.50|5907.12|6.64|
|no_edge_gnn|23/30|5879.97|5937.20|7.79|
|action_mlp|25/30|5664.43|5666.02|10.19|

新VALIDATION：Full GNN的B32可行数为88/100，平均/中位Cmax为5839.28/5792.97秒，中位在线耗时5.70秒。
Cmax仅汇总B32可行结果，运行时间包含失败运行；全部记录保存在新CSV。
原始VALIDATION准入：未通过；已保存TEST记录0条。配对差异、初始改善、失败详情及训练记录见[现有实验报告](docs/FIXED_EUCLIDEAN_SPLIT_EXPERIMENT.md)。

## 3000 TRAIN 教师与离线 HPC 入口

`scripts/run_fixed_taskset_experiment.py scale3000-teachers --method wag_vns --workers 56`
读取已有的 3000 个 TRAIN，固定拆分仍调用 `generate_taskset()`。HGA 使用
`--method hga`，包含原始 40 个 TRAIN，按原子任务数排序分十层；每层保留旧的
96 个非原始排样，再从未选排样中均匀补选 100 个，共 2000 个。旧的 1000 个选择
完整保留，已有完整预算结果继续复用。`--method both` 顺序执行两个算法。
WAG 保持 500 轮，HGA 保持 200000 个有效子代和 ROUTE_CYCLE VND；每个子进程
及 NumPy/Numba/BLAS 线程数为 1。`--check-only` 只检查输入、选择和覆盖，不启动求解。
教师批处理默认使用一个 ProcessPoolExecutor，最多 56 个进程并行，每进程 1 个计算线程。
WAG 和 HGA 顺序执行；可用 `--workers` 在 1～61 范围内调整 Windows 并发。
不使用多个进程池或处理器组绑定。

结果保存到 `results/native_priority/scale3000_teachers/{wag_vns,hga}.csv`；必要时续写
`wag_vns_002.csv` 等小于 100MB 的分片。父进程逐条写入并 flush，断点恢复先移除
未写完的最后一行。按排样复用当前 adapter 的完整历史和已有原生结果，完整 DEADLOCK
也跳过，ERROR/INCOMPLETE 可重试。不同历史 seed 优先选完整 FEASIBLE 中 native_cmax_s
最低的记录。新排样 seed 为排序后的全体 TRAIN 序号加 20261110，两种算法一致。

`scripts/run_gnn_vns_br.py teacher-check --dataset scale1000` 检查 WAG 3000/HGA 2000
完整预算覆盖；缺失 ID、重复完成键或无效 FEASIBLE 教师会明确报错。完整训练使用
`train --dataset scale1000 --variant full_gnn --epochs 24 --training-seed 20261126 --label-workers 56 --train-threads 56 --weights models/gnn_vns_br_atomic_16d_scale3000.pt`，
不传 `--layouts`。训练前执行相同覆盖检查，合并历史、既有原生及新分片教师，
只采用有限正 native_cmax_s、完整四机器人路线/方向和正确预算的 TRAIN FEASIBLE 方案。
若某个 TRAIN 未产生有效 Pairwise 样本也会明确停止；不静默把全量训练缩为部分排样。
网络、16 维动作、原生评价和当前监督方法保持不变；标签仍只存内存。

监督样本按排样分给一个最多 56 进程的池，每个工作进程的 Numba/PyTorch/BLAS 线程为 1。
父进程只读取一次 TRAIN 和教师，每次派发单个排样及其教师；图与比较对通过 NumPy 数组传回，
按输入排样顺序汇总。标签池完全退出后，单个模型优化进程使用 56 个 CPU 线程。
两项 CLI 默认均为 56，`--workers` 是 `--label-workers` 的别名；可单独降低 `--train-threads`。
56 线程不保证比少量线程更快，尤其是小图；它不代表同时训练 56 份模型。

标签随机种子为 training_seed 加所选 TRAIN layout_id 排序后的零基序号，
使本版串行和并行标签一致；它与旧版共享一个全局串行随机流的样本不保证逐项一致。
离线初始化保留原有最多 6 次构造尝试，不因工作进程启动/JIT 竞争耗时而提前截断；
在线搜索的时间上限保持原样。每个排样完成即显示累计数量，等待时每 10 秒显示进度。
工作进程失败会停止训练；Ctrl+C 取消待运行任务并等待在途任务清理。
中途标签和优化器只在内存，最终模型保存前中断会从标签阶段重新开始，WAG/HGA CSV 继续复用。
已有模型先由当前 load_model 读取后跳过，损坏或未写完的模型明确报错并保留原文件。

本机仅运行针对性测试、少量排样的真实 Windows 多进程及单步优化验证，不启动全量
基线或监督训练。离线交付见同级 `DRL_HPC_TRAIN_PACKAGE/README_HPC_CMD.md`。

## HPC 完成结果回迁（2026-11-28）

HPC 已完成的结果按用途复制到现有目录，迁移包内源文件保留，仅新增已确认必要的 4 个文件。

|分类|本项目内文件|字节数|内容|
|---|---|---:|---|
|模型|models/gnn_vns_br_atomic_16d_scale3000.pt|279396|Full GNN 权重、归一化、训练设置和完整逐轮记录|
|WAG 教师|results/native_priority/scale3000_teachers/wag_vns.csv|99974548|2781 个新增 TRAIN 结果|
|WAG 教师续片|results/native_priority/scale3000_teachers/wag_vns_002.csv|6036181|167 个新增 TRAIN 结果，现有读取入口自动合并|
|HGA 教师|results/native_priority/scale3000_teachers/hga.csv|66948552|1958 个新增 TRAIN 结果|

4 个文件总计 173238677 字节，逐字节核对与源文件一致，单文件均小于 100000000 字节，保持原格式，无需压缩。
TRAIN 数据与必要历史结果原已齐全，继续复用现有 52 个 WAG、42 个 HGA 结果。合并后 WAG 覆盖 3000 个、HGA 覆盖 2000 个 TRAIN，全部 FEASIBLE，DEADLOCK/INFEASIBLE/NUMERIC_FAILURE 均为 0，缺失和重复完成键均为空。

模型完成 24 轮，保存内部留出损失最小的第 23 轮，参数数为 27993；2400 个 TRAIN 排样用于优化，600 个完整 TRAIN 排样内部留出，集合不交叉。共生成 14162 个监督图和 3622757 对比较。选中轮的训练损失为 0.2956300426，内部留出损失为 0.2999727236，内部留出 Pairwise 准确率为 86.7329%；这些指标不是 VALIDATION/TEST 泛化结果。
HPC 总离线耗时 5493.740272 秒（约 91.56 分钟），其中模型训练 5177.084110 秒（约 86.28 分钟），使用 56 个标签进程、模型训练 56 线程。样本和优化器未另存文件，训练信息已包含在同一模型中。

模型已通过本项目默认 `load_model('scale1000', 'full_gnn')` 读取，参数全部有限；教师由现有 `teacher-check --dataset scale1000` 入口检查覆盖、预算及路线结构，不重新运行 WAG/HGA 或全量训练。

## GAT 深度敏感性与独立 VALIDATION

`BottleneckGAT` 支持 1/2/3/4 层，逐层 64 维、4 heads，保留原有 `layer1`/`layer2` 参数名、投影、反馈嵌入、边处理和评分头。旧 checkpoint 缺少 `gat_layers` 时按 2 层加载。其他控制模型不参与层数扩展。

`depth-train --dataset scale1000 --depths 1 3 4 --epochs 24 --training-seed 20261126 --label-workers 56 --train-threads 56` 使用现有 3000 TRAIN 和教师，一次生成内存标签，依次训练三个新深度；保持现有 2400/600 排样划分和全部训练/候选设置，并核对两层记录中的监督生成设置和普通统计。
已有两层模型直接复用。新模型分别保存为 `models/gnn_vns_br_atomic_16d_scale3000_gat1.pt`、`..._gat3.pt`、`..._gat4.pt`；各自按内部留出损失选择最佳轮次。可加载且设置一致的已完成模型跳过，其他历史权重不覆盖。

`depth-validation --dataset scale1000 --workers 56 --seed 20261110` 只读取 `data/weld_layout/scale1000/validation.jsonl` 的 500 个独立排样，四深度共 2000 个组合，以相同 seed 调用现有 `run_one()` 和原生 GNN-VNS-BR。56 个进程每个 1 计算线程，不读取 TEST，不调用旧准入判断。
唯一结果为 `results/native_priority/gnn_depth_sensitivity_validation.csv`，父进程逐组合追加，按“深度/排样/seed”恢复；错误可重试，完整结果跳过。不可行 Cmax 留空，不保存重复方案。
控制台输出各深度可行率、可行 Cmax 和运行耗时均值/中位数；相对两层只比较共同可行排样，报告胜平负、相对变化中位数及按排样重采样 10000 次的 95% Bootstrap 中位数区间。负相对变化表示改善，平局容差为 1e-6 秒。

HPC 直接使用已有 `commands/04_train_gnn_16d.cmd depth-train ...` 和 `depth-validation ...`，完整两步命令、增量迁移清单及恢复说明见同级迁移包的 `README_HPC_CMD.md`。本次只扩入一份 500 排样验证 JSONL；不重复复制 TRAIN、教师、依赖和已有模型。

## 深度模型与独立验证结果回迁（2026-11-28）

HPC 完成后的 3 个新深度模型和 1 个验证 CSV 已复制到本项目现有分类目录，迁移包源文件保留，原两层模型继续复用。

|分类|本项目内文件|字节数|
|---|---|---:|
|GAT-1 模型|models/gnn_vns_br_atomic_16d_scale3000_gat1.pt|260214|
|GAT-3 模型|models/gnn_vns_br_atomic_16d_scale3000_gat3.pt|298770|
|GAT-4 模型|models/gnn_vns_br_atomic_16d_scale3000_gat4.pt|318016|
|独立验证结果|results/native_priority/gnn_depth_sensitivity_validation.csv|246815|

本次 4 个文件总计 1123815 字节，均小于 100000000 字节，无需压缩；复制后逐字节核对与源文件一致。三个新模型均完成 24 轮，最佳轮次分别为 GAT-1 第 21 轮、GAT-3 第 24 轮、GAT-4 第 23 轮；加载正常、参数全部有限，训练划分、归一化及监督生成记录与两层模型一致。

验证结果恰有 2000 条完整且唯一的“深度/排样/seed”记录，四种深度各覆盖 500 个独立 VALIDATION 排样，seed 统一为 20261110。无缺失、重复完成键或 ERROR 记录；其中 1453 条 FEASIBLE、547 条 DEADLOCK，失败结果和空 Cmax 均原样保留。

|GAT 层数|可行数/500|可行率|死锁数|可行原生 Cmax 均值（秒）|可行原生 Cmax 中位数（秒）|运行时间中位数（秒）|
|---:|---:|---:|---:|---:|---:|---:|
|1|362|72.4%|138|5804.630769|5744.576485|3.771829|
|2|364|72.8%|136|5782.057072|5754.296128|3.665526|
|3|361|72.2%|139|5777.210251|5758.589337|3.907758|
|4|366|73.2%|134|5776.650396|5760.567767|3.789940|

上表的 Cmax 仅统计各深度自身可行的排样，深度之间的比较应使用共同可行排样的配对统计。完整配对结果、胜平负及 Bootstrap 区间可由现有 `depth-validation` 入口重新输出；已在本地确认 completed=2000、pending=0、workers=0，仅汇总读取，未新增搜索，CSV 内容保持不变。

## 四种 GAT 深度的原生 DEADLOCK 诊断

按用户最新确认，`deadlock-diagnose --dataset scale1000 --depths 1 2 3 4 --seed 20261110 --workers 56` 从原深度结果动态筛选各层 VALIDATION、原 seed 的 DEADLOCK：1/2/3/4 层分别 138/136/139/134 条，共 547 个“深度/排样”组合，涉及 140 个不同排样，其中 134 个四层均为 DEADLOCK。各层使用对应的已训练权重和原 ScientificConfig、BRConfig、原生搜索，只重放原已失败的组合。

可选诊断附着在 `FixedWorkspace.evaluate()` 原本一次 `_priority_arrays()` 调用中，记录同轨初始检查、实际尝试的 forward/reverse、当前操作或 WAIT 的失败，以及第一个跨轨冲突。原 `_numeric_conflict()` 的决策逻辑不变，观察时分别计算不越位和 TCP 标志；诊断缓冲随状态缓存，`run_one()` 仅解码最终缓存，不补调度。
GNN 仍不传会改变提前返回行为的 `pair_status` 参数。诊断单独记录 pair_status：1=通过、-1=失败、0=未执行到；保留未尝试的优先级分支。操作编码仍为 MOVE=0、SETUP=1、WELD=2、POST=3、WAIT=4。

唯一主结果为 `results/native_priority/gnn_deadlock_diagnosis.csv`，包含深度、独立约束标志、各实际分支的机器人/操作/原生作业 ID、WAIT 和操作重叠时间、TCP 区间与冲突位置。父进程逐组合追加、按“深度/layout_id/seed”恢复，错误可重试，同一排样不同层不会互相跳过；重放成非 DEADLOCK 时标记 REPRODUCTION_MISMATCH，不纳入死锁原因统计。
`has_wait_conflict` 包括被另一优先级替代的失败分支，`decisive_wait_conflict` 单独指出最终失败环节是否涉及 WAIT，不能把两种计数混同。跨轨仍只检查两条轨道各自排好的时间线，不额外插入 WAIT 或全局重新派工。

按层分别统计各类原因，同时输出全部组合的总计，以及四层共同失败排样的原因阶段/决定性 WAIT 标志一致性。56 个工作进程各加载四个模型一次，每进程单线程，按任务选择对应层数。
实现阶段本机检查覆盖开关数组不变性、独立约束/WAIT/跨轨案例、缓存无重复评价、动态 547 筛选、分层断点恢复、真实少量可行与死锁 Smoke 和双进程运行；完整诊断由 HPC 执行，已完成结果见下节。HPC 入口为原包新增的 `commands/05_diagnose_deadlocks.cmd`，完整增量清单和恢复说明见包内 `README_HPC_CMD.md`。

## 四层 DEADLOCK 诊断结果回迁（2026-11-28）

唯一新增数据为 `results/native_priority/gnn_deadlock_diagnosis.csv`，3743800 字节（约 3.74MB），已从现有 HPC 包对应目录分类复制，逐字节核对一致，源文件保留，无需压缩。模型、源代码、原验证结果和验证数据与现有 DRL 副本一致，继续复用。

547 条原始“深度/排样/seed”组合全部完整且唯一，并全部重现为 DEADLOCK。GAT-1/2/3/4 分别为 138/136/139/134 条，涉及 140 个不同排样；无缺失、重复完成键、ERROR 或 REPRODUCTION_MISMATCH，所有记录的搜索轮数和原生评价次数均与原验证记录一致。

|GAT 层数|重现死锁|同轨双优先级均失败|任意失败分支出现 WAIT 冲突|WAIT 同轨不越位|WAIT TCP|跨轨操作时间线|
|---:|---:|---:|---:|---:|---:|---:|
|1|138|132|133|133|26|4|
|2|136|131|132|132|27|4|
|3|139|130|131|131|27|8|
|4|134|129|131|131|28|4|
|合计|547|522|527|527|108|20|

最终失败环节为：同轨两种固定优先级均失败 522 条（95.43%）、跨轨操作时间线冲突 20 条、跨轨初始 TCP 干涉 2 条、同轨初始顺序冲突 3 条。同轨初始 TCP 干涉为 0。
决定性失败涉及 WAIT 的为 522 条；另有 5 条在被其他优先级替代的失败分支中出现 WAIT 冲突，但最终死锁发生在其他环节。WAIT 的不越位与 TCP 标志允许重叠：527 条记录中均观察到 WAIT 不越位，其中 108 条还观察到 WAIT TCP，不应将这两列相加。

四层共同失败的 134 个排样均成功共同重现；131 个最终失败阶段完全一致，132 个决定性 WAIT 标志一致。当前主要失败环节集中在同轨固定优先级调度及其 WAIT 约束。这些记录定位了当前策略拒绝方案的环节，不能据此证明排样在其他调度策略下也物理无解。

本地现有 `deadlock-diagnose` 入口已读取 completed=547、pending=0、workers=0 并复现各层汇总，未提交新的搜索任务，CSV 内容保持不变。详细机器人、操作、原生作业 ID、时间和位置保留在同一 CSV 的分支 JSON 列中，没有新增独立报告或样本副本。


## HGA-TCP-GI：初始化插入K=2

HGA专属IAFGI及其回溯实现已移除；WAG-IAFGI保留。固定任务集可显式传入init_mode="tcp_gi"：随机任务顺序与original一致，只评价前两个原始贪心插入方案的真实TCP调度，首个可行即接受，都失败按既有POST进度比较，平局保留首选。完整构造后走原repair、初评、VND和遗传进化。

20组shortest=False/True的初始化配对已完成，两组均0/20可行，无共同可行初解，因此保留shortest=False。500条旧original原值保存为results/tcp_event_v1/hga_original_spacing_0p5_500.csv，原500个排样JSONL保留。

本次100组严格配对通过scripts/run_hga_tcp_gi_k2_100.py执行，两组均vnd_tcp_candidate_cap=None；初始化GI的K=2不等于此前VND-K2。旧版一次完整子代TCP结果不能充当当前original对照，需在HPC跑当前original和TCP-GI各100次。20组初始化检查与正式实验在CSV中以phase分开，当前正式0/200。离线HPC运行和恢复命令见DRL_HPC_TRAIN_PACKAGE/README_HPC_CMD.md。
