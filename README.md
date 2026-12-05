# 双滑轨四机器人焊缝分配与排序

## 当前验证：S3a-only 200例HGA/GNN/共享初始化配对

复用完成的3000例S3a HGA-K2教师、75个正负标签分片和S3a GAT-2模型；本轮不重新训练或生成标签。
`scripts/run_s3a_validation_200.py`从独立0.5m VALIDATION 500例按原子任务规模分10层、固定种子各抽20例，排除已有六例Pilot。
A为完整200000子代HGA-K2；B为现有first_feasible初始化+GNN；C原样恢复同一次A的initial_candidate后运行相同GNN重构。B/C各175秒、最多200轮，初始化与重构随机数独立。C恢复只有一次原生TCP，最终复用原生数组。
当前固定清单和真实完成数量见`results/tcp_event_v1/s3a_validation_200/`。正常失败保留；ERROR/中断项续跑，已完成的A/B/C不会重复执行。
现有HPC包的`commands\run_s3a_validation_200.cmd`默认完成验证和汇总；`audit`仅检查，`summary`仅汇总。解释器和执行目录见包根`README_HPC_CMD.md`，最多56个按实际资源分配的单线程工作进程。当前本地为8核笔记本，无远程连接配置；正式结果尚未在本会话运行。

## 当前训练：S3a-only 3000例HGA-K2与GAT-2

只使用已有0.5m TRAIN，在当前S3a-only下重新执行全部3000例K2搜索，生成75个新监督分片并训练GAT-2。本轮不删除或覆盖历史结果，也不将旧策略结果复用为当前完成记录。
新输出为`results/tcp_event_v1/hga_k2_0p5m_s3a_teachers/`、`data/gnn_rule_guided/hga_k2_0p5m_s3a/`及`models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m_s3a.pt`。
现有HPC包使用`commands\run_hga_k2_gat2_s3a.cmd all`，最多56个实际分配的worker/训练线程；`commands\prepare_hga_k2_gat2_s3a_hpc.cmd`直接在现有HPC根目录的commands/project内准备必要文件，不创建嵌套迁移目录。当前正式进度以新教师目录唯一summary.md为准，不重跑已完成六例Pilot或500例验证。


## 文献式候选仲裁与关键阻塞选择（独立50组实测）

直接读取已有50组固定输入与S0/S1/S2记录，没有重建WAG、重复旧策略实验或重训GNN。
S3a只对真实冲突候选按剩余纯WELD工作量仲裁，39/50可行；相对S1的26/50净增加13例且没有丢失原成功样本，保留全部19个原可行样本。
S3a额外恢复原S2失败的`train_42`，但总体仍低于S2的43/50，不能直接替换S2。
S3b按不同被阻塞候选数选择关键操作并做正时长循环剪枝，42/50可行；没有恢复原S2失败7例，丢失`scale_train_2592`，不升级为生产/训练默认。
两项独立测试，没有叠加。原S2仍使用first选择；S3b仅作为显式实验复现选项。
167项相关测试通过。安全距离、完整连续运动/WAIT检查、固定分配、方向和初始TCP均保持。
结果为`results/tcp_event_v1/dispatch_reorder_0p5m/arbitration_{results.csv,cases.jsonl,summary.md}`，原三份结果文件逐字节未变。
入口：`python -B -u -X utf8 scripts/run_spacing_deadlock_experiment.py --stage dispatch-arbitration`；`--arbitration-phase summary`只刷新新报告。

## 固定安全约束下的调度解空间扩展（50组实测）

复用已有`spacing_deadlock_0p5_layouts.jsonl`的50组0.5m输入和WAG original初始化；50组重建状态全部与历史一致。
原贪心S0可行19/50，动态任务选择S1可行26/50，动态选择加128节点冲突分支S2可行43/50。
S1恢复原31死锁中的7例，S2再恢复17例；原19个可行样本全部保持。剩余3例预算耗尽、4例当前分支规则穷尽，均不是物理无解证明。
所有策略固定任务归属、逐任务方向和原始初始TCP，共用原生3.5m/3.0m连续干涉及完整WAIT检查；MOVE从当前真实TCP重建。
S2恢复的24例中18例改变内部顺序、6例只改变派工时序；本实验验证的是整个调度策略扩展。
结果和案例见`results/tcp_event_v1/dispatch_reorder_0p5m/{results.csv,summary.md,cases.jsonl}`；本机S2中位1.579毫秒、最大0.234秒（不含JIT）。
使用指定解释器，在DRL下执行`python -B -u -X utf8 scripts/run_spacing_deadlock_experiment.py --stage dispatch-reorder --reorder-phase all`；已保存结果自动复用，`--reorder-phase summary`只刷新汇总。
本轮165项相关测试通过。没有训练GNN、修改WAG/HGA策略、重做旧回溯/路线恢复或生成排样；生产默认仍为原贪心入口。
S3尚未实施：当前没有与这批几何配套、可直接复用且经真实运动学/机械臂碰撞验证的避让路径或等待位。

## 本地初始化、双机器人邻域与轨迹微调 Pilot

在 DRL 下使用 `D:\pybullet_test\.venv\Scripts\python.exe -B -u -X utf8 scripts/run_gnn_vns_br.py pilot-all`。
入口复用现有0.5m数据和HGA-K2教师，固定选择30个TRAIN及20个VALIDATION；`--pilot-check-only`只读打印选择。
分阶段支持 `pilot-data`、`pilot-train`、`pilot-validate`、`pilot-summary`，按已保存layout/方案续跑。
同一初始化入口保留First Feasible并支持Best-of-6，均最多5秒/32次原生评价。
扩展配置为alpha12、anchors16、每邻域共享60候选、实际完工时间最高的两个源机器人、严格Top-5、最多5次扰动；每例总上限20秒。
每个TRAIN最多保存5个不同的完整可行教师/初始化/实际搜索状态，训练与推理共用候选生成器。原GAT-2权重增量微调12轮、lr=1e-4，按完整layout划分24/6内部留出。
结果仅写 `results/tcp_event_v1/gnn_local_pilot/{results.csv,summary.md,trajectory_supervision.pt}` 及 `models/tcp_event_v1/gnn_vns_br_trajectory_pilot.pt`，均小于100MB。
Baseline直接复用历史GAT-2验证，原上限180秒且没有初始Cmax，不能冒充严格20秒同预算消融；新四方案统一20秒。实验完成数量和结论以本地Pilot汇总为准。
不重跑3000个教师、75个旧标签分片或GAT深度实验，不使用TEST，不启动HPC。

## 当前阶段：统一调度器与HGA-K2 / GAT-2端到端Pilot

当前共享TCP入口为S3a-only（NATIVE_TCP_S3A_ONLY_V1），直接返回S3a候选仲裁结果，不运行S2-first、S2回退或S3b。SD=3.5m、DD=3.0m以及MOVE/SETUP/WELD/POST/WAIT连续安全检查保持当前实现。旧组合策略实验仅为历史记录，不作为当前教师、标签或模型来源。
HGA初始化、种群、编译的M1–M6 VND和子代使用同一原生内核，保持200000有效子代及VND TCP候选预算2。GAT-2初始化、候选评价和VNS共用该内核，最终结果复用已算时间线。缓存保留完整调度参数，包括节点和时间预算。
现有入口为`scripts/run_hga_k2_0p5m_train.py --stage unified-pilot`，使用`D:\pybullet_test\.venv\Scripts\python.exe -B -u -X utf8`从DRL目录运行。当前先运行`--unified-phase profile --workers 1`，2000有效子代短跑不计入完整T2；`profile-cost`用于分项计时，`profile-dispatch`用于固定输入的限时测量。预算确定后再运行combined、rescore、hga、gat。阶段结果保存在`results/tcp_event_v1/unified_scheduler_pilot/{results.csv,summary.md}`。
组合调度50例实测44例可行，保留原19例；50份旧教师中45份完整路线可直接重调度，其余5份无保存路线；GAT-2诊断50例全部可行。HGA完整T2重算进度和最终3000例教师决策以本轮summary为准。本阶段不训练网络、不重新生成排样、不运行WAG或其他GAT深度，也不启动3000例全量教师搜索。
旧3000例教师、旧标签和checkpoint只用于历史对照。未来正式教师目录为`results/tcp_event_v1/hga_k2_0p5m_unified_teachers/`，标签为`data/gnn_rule_guided/hga_k2_0p5m_unified/`，模型为`models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m_unified.pt`，验证结果为`results/tcp_event_v1/hga_k2_0p5m_unified_validation/`。本阶段未生成这些训练产物；默认推理不再自动回退到旧checkpoint。
旧实现和专属训练产物须等端到端实验通过后再清理，实际清理清单见本轮summary。完整旧教师路线在替代数据生成前保留。`data/weld_layout/scale1000/`及`scale1000_0p5m/`的TRAIN/VALIDATION/TEST原始数据完整保留，TEST不参与本阶段。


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

原始排样、固定任务转换和机器人硬资格约束均沿用当前实现。0.3m与0.5m原始TRAIN/VALIDATION/TEST均保留。
当前统一调度器流程只读取0.5m原始排样。旧教师目录`results/tcp_event_v1/hga_k2_0p5m_teachers/`的路线供T1对照；旧GAT-2 checkpoint仅由本轮Pilot显式加载。正式标签和模型采用上文的`unified`路径，不把旧调度标签当作新监督数据。
本阶段运行现有K2入口的`unified-pilot`，不运行网络训练或其他深度对照。完整3000例教师是否值得重搜由50例T1/T2配对实验决定。
下列Pilot及历史B32文字仅为历史记录，不作新0.5m模型的权重、调度口径或对照。独立验证只在共同可行排样上比较真实native Cmax，失败Cmax为空。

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

## HGA-TCP-GI：初始化插入K=2

HGA专属IAFGI及其回溯实现已移除；WAG-IAFGI保留。固定任务集可显式传入init_mode="tcp_gi"：随机任务顺序与original一致，只评价前两个原始贪心插入方案的真实TCP调度，首个可行即接受，都失败按既有POST进度比较，平局保留首选。完整构造后走原repair、初评、VND和遗传进化。

20组shortest=False/True的初始化配对已完成，两组均0/20可行，无共同可行初解，因此保留shortest=False。500条旧original原值保存为results/tcp_event_v1/hga_original_spacing_0p5_500.csv，原500个排样JSONL保留。

本次100组严格配对通过scripts/run_hga_tcp_gi_k2_100.py执行，两组均vnd_tcp_candidate_cap=None；初始化GI的K=2不等于此前VND-K2。旧版一次完整子代TCP结果不能充当当前original对照，需在HPC跑当前original和TCP-GI各100次。20组初始化检查与正式实验在CSV中以phase分开，当前正式0/200。离线HPC运行和恢复命令见DRL_HPC_TRAIN_PACKAGE/README_HPC_CMD.md。
