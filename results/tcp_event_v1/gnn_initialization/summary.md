# GNN-VNS-BR 原生可行初始化实验

仅运行 MRV 连续合并段与原生 TCP 反馈 Beam 初始化；不运行 VNS、教师算法或 GNN 训练。
配置：TCP_SCIENTIFIC_CONFIG_V1 / TCP_SCOPE_V1 / NATIVE_TCP_OPERATION_EVENT_V1。
Beam=3，优先父焊缝=2，每状态原生候选上限=8；每例预算见 CSV。
耗时包含数值工作空间构建和初始化，首次原生编译在计时前预热。
TRAIN 复用 wag_vns_50.csv 的 50 个 layout_id 与 seed，仅读取选择字段。
VALIDATION 按原子任务数与 layout_id 排序分十个等频层，每层取十个固定分位数；seed=20261129。
同一排样的多次尝试逐行保留；下表使用每个 (split, layout_id, seed) 的最后一次尝试。

| 数据集 | 完成/目标 | FEASIBLE | DEADLOCK | 初始冲突 | 结构非法 | 数值异常 | 可行率 | 中位时间(s) | 最大时间(s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TRAIN | 50/50 | 15 | 35 | 0 | 0 | 0 | 30.00% | 6.4422 | 10.6305 |
| VALIDATION | 0/100 | 0 | 0 | 0 | 0 | 0 | — | — | — |

TRAIN 可行初解真实 Cmax：中位 12048.875848s，范围 [7627.996872, 15692.840330]s；原生调用中位 3636.5 次。

## 逐例失败

| split | layout_id | seed | 状态 | 原子覆盖 | 直接原因 |
|---|---|---:|---|---:|---|
| train | scale_train_1646 | 20261129 | DEADLOCK | 185/185 | BEAM_EXHAUSTED; native_code=2; covered=185/185; pending=R2:MOVE:P10-W08-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_0511 | 20261129 | DEADLOCK | 188/188 | BEAM_EXHAUSTED; native_code=2; covered=188/188; pending=R1:POST:P18-W03-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_1730 | 20261129 | DEADLOCK | 177/177 | BEAM_EXHAUSTED; native_code=2; covered=177/177; pending=R1:WELD:P07-W11-S01::seg_000, R2:MOVE:P16-W01-S01::seg_000, R4:WELD:P13-W12-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_1070 | 20261129 | DEADLOCK | 180/180 | EVALUATION_LIMIT; native_code=2; covered=180/180; pending=R1:MOVE:P11-W04-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2702 | 20261129 | DEADLOCK | 173/173 | BEAM_EXHAUSTED; native_code=2; covered=173/173; pending=R4:POST:P10-W02-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_0481 | 20261129 | DEADLOCK | 172/172 | BEAM_EXHAUSTED; native_code=2; covered=172/172; pending=R2:POST:P09-W01-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2831 | 20261129 | DEADLOCK | 172/172 | BEAM_EXHAUSTED; native_code=2; covered=172/172; pending=R4:POST:P01-W06-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2157 | 20261129 | DEADLOCK | 168/168 | BEAM_EXHAUSTED; native_code=2; covered=168/168; pending=R2:WELD:P10-W01-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_1073 | 20261129 | DEADLOCK | 171/171 | EVALUATION_LIMIT; native_code=2; covered=171/171; pending=R2:MOVE:P09-W10-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_1559 | 20261129 | DEADLOCK | 170/170 | BEAM_EXHAUSTED; native_code=2; covered=170/170; pending=R2:POST:P19-W05-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_1813 | 20261129 | DEADLOCK | 169/169 | BEAM_EXHAUSTED; native_code=2; covered=169/169; pending=R4:MOVE:P04-W02-S01::seg_009; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_0784 | 20261129 | DEADLOCK | 166/166 | BEAM_EXHAUSTED; native_code=2; covered=166/166; pending=R1:POST:P03-W02-S01::job_000_012; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2153 | 20261129 | DEADLOCK | 164/164 | BEAM_EXHAUSTED; native_code=2; covered=164/164; pending=R4:POST:P08-W05-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_1453 | 20261129 | DEADLOCK | 165/165 | BEAM_EXHAUSTED; native_code=2; covered=165/165; pending=R3:WELD:P04-W01-S01::job_000_012; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | train_60 | 20261129 | DEADLOCK | 163/163 | BEAM_EXHAUSTED; native_code=2; covered=163/163; pending=R4:POST:P03-W01-S01::job_000_012; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_1053 | 20261129 | DEADLOCK | 163/163 | EVALUATION_LIMIT; native_code=2; covered=163/163; pending=R2:POST:P08-W01-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2963 | 20261129 | DEADLOCK | 160/160 | BEAM_EXHAUSTED; native_code=2; covered=160/160; pending=R2:POST:P19-W01-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_0345 | 20261129 | DEADLOCK | 160/160 | EVALUATION_LIMIT; native_code=2; covered=160/160; pending=R3:POST:P14-W04-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_0859 | 20261129 | DEADLOCK | 157/157 | BEAM_EXHAUSTED; native_code=2; covered=157/157; pending=R1:WELD:P09-W04-S01::seg_000, R2:MOVE:P08-W02-S01::job_006_012, R3:WELD:P03-W02-S01::job_000_012; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2589 | 20261129 | DEADLOCK | 167/167 | BEAM_EXHAUSTED; native_code=2; covered=167/167; pending=R1:WELD:P16-W03-S01::seg_000, R2:POST:P23-W02-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_1078 | 20261129 | DEADLOCK | 176/176 | EVALUATION_LIMIT; native_code=2; covered=176/176; pending=R3:POST:P06-W03-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_0427 | 20261129 | DEADLOCK | 154/154 | BEAM_EXHAUSTED; native_code=2; covered=154/154; pending=R3:WELD:P13-W02-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2930 | 20261129 | DEADLOCK | 166/166 | BEAM_EXHAUSTED; native_code=2; covered=166/166; pending=R1:WELD:P15-W02-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_0363 | 20261129 | DEADLOCK | 158/158 | BEAM_EXHAUSTED; native_code=2; covered=158/158; pending=R4:POST:P19-W05-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_0622 | 20261129 | DEADLOCK | 151/151 | BEAM_EXHAUSTED; native_code=2; covered=151/151; pending=R3:POST:P09-W03-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_0254 | 20261129 | DEADLOCK | 150/150 | EVALUATION_LIMIT; native_code=2; covered=150/150; pending=R1:WELD:P11-W09-S01::seg_000, R4:POST:P14-W04-S01::job_000_005; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2592 | 20261129 | DEADLOCK | 147/147 | BEAM_EXHAUSTED; native_code=2; covered=147/147; pending=R1:WELD:P07-W01-S01::job_000_006, R2:POST:P03-W07-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2991 | 20261129 | DEADLOCK | 148/148 | BEAM_EXHAUSTED; native_code=2; covered=148/148; pending=R2:POST:P03-W02-S01::seg_000, R4:POST:P15-W04-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2062 | 20261129 | DEADLOCK | 146/146 | BEAM_EXHAUSTED; native_code=2; covered=146/146; pending=R3:MOVE:P12-W01-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | train_15 | 20261129 | DEADLOCK | 139/139 | BEAM_EXHAUSTED; native_code=2; covered=139/139; pending=R3:SETUP:P15-W01-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2051 | 20261129 | DEADLOCK | 138/138 | BEAM_EXHAUSTED; native_code=2; covered=138/138; pending=R1:POST:P04-W07-S01::seg_000, R3:WELD:P04-W05-S01::seg_000, R4:SETUP:P04-W09-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2680 | 20261129 | DEADLOCK | 131/131 | BEAM_EXHAUSTED; native_code=2; covered=131/131; pending=R2:POST:P08-W01-S01::job_006_012; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_0706 | 20261129 | DEADLOCK | 125/125 | BEAM_EXHAUSTED; native_code=2; covered=125/125; pending=R3:WELD:P14-W04-S01::job_000_002; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_0734 | 20261129 | DEADLOCK | 152/152 | BEAM_EXHAUSTED; native_code=2; covered=152/152; pending=R3:MOVE:P09-W01-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |
| train | scale_train_2921 | 20261129 | DEADLOCK | 154/154 | BEAM_EXHAUSTED; native_code=2; covered=154/154; pending=R2:POST:P09-W02-S01::seg_000; feedback_reconstruction=1; witness=best_coverage_then_deadlock_then_posts |

## 验收判断

尚未完成验收：TRAIN 未达到 50/50 或 VALIDATION 尚未完成/未达到 95/100。
DEADLOCK 仅表示本次构造在预算内失败，不能解释为该排样物理上不存在可行解。
失败行 Cmax 留空；没有使用后续局部搜索的成功替代初始化成功。

## 算法实际执行过程

1. 在现有 FixedWorkspace 内读取固定原子任务、fixed_lookup、fixed_starts 和 fixed_stops。按父焊缝前端推进，仅追加一个具有共同执行资格的连续合并段；下一段禁止沿用相邻前段的机器人，因此后续合并不会改写已有路线节点或方向。
2. MRV 使用排除前段 owner 后的实际可选机器人数量。第一个父候选保留约束数量、空间交互、加工量的优先顺序；第二个候选在同样最小资格数量中考虑当前路线的空间交互和已激活机器人。每个候选父保留最大合法段的机会，避免短段把全部最大段挤出。
3. 每次至多选择四个“连续段、机器人”组合，各评价两个方向，共至多八个原生候选。加工负载、空走时间以及同轨和跨轨几何交互只用于候选排序，不能判定可行。
4. validate_partial 检查覆盖不重复、资格、方向和连续合并；evaluate_partial 经 _priority_arrays、tcp_event_arrays 到唯一一次 tcp_dispatch_templates，直接取得本次 code。code=1 为初始冲突，code=2 即使零操作仍是 DEADLOCK，数值异常单列。
5. Beam 宽度三，保留低交互可行前缀、加工代价可行前缀以及至少一个有进度的死锁前缀（存在时）。死锁分支按已完成原子量、POST 和操作进度排序，不使用不存在的 Cmax。未覆盖实际焊缝长度用于剩余加工下界，不能把不同覆盖程度简单当作相同进度。
6. 首轮 Beam 耗尽后，至多依据真实未提交操作的父焊缝重构一次。两轮共享原来的 5000 次原生调用预算和同一 60 秒截止时间，重复路线命中已有缓存；这不是增加预算，也不调用其他算法。失败记录的状态、返回码、覆盖量和 pending 操作来自同一个实际候选；两轮之间优先选覆盖更多、同覆盖时原生 DEADLOCK、再比较 POST 进度。
7. 仅完整覆盖且本次原生 code=0 的状态才返回成功，操作数组直接保存在 State。主算法在进入 GNN 和 M1～M6 前要求 FEASIBLE，否则明确报初始化失败；schedule_result 仅封装现有数组。离线监督和 prepare 仍使用原 initialize 入口。

与原四种方法的差异是：直接构造不会回写前缀的连续合并作业，持续使用原生部分调度反馈并保留小规模分支，不从六个完整贪心方案中挑选 DEADLOCK，也不依赖后续 VNS 恢复初始化可行性。

## 修改文件与范围

| 文件（相对 DRL） | 修改内容及原因 |
|---|---|
| src/mrta_search/gnn_vns_br.py | 增加部分验证和评价、连续段 MRV Beam 可行初始化及一次阻塞反馈重构；修正状态识别；主入口失败时停止。 |
| src/mrta_reference/tcp_scheduler.py | tcp_event_arrays 增加可选 native_code 输出，保持原四元返回，原生派工逻辑不变且仍只调用一次内核。 |
| src/mrta_baselines/wag_vns.py | _priority_arrays 追加并透传可选 native_code，原有参数顺序和其他调用行为保持兼容。没有运行 WAG 算法。 |
| scripts/run_gnn_vns_br.py | 增加 init-only、精确 TRAIN 选择、确定性分层 VALIDATION 选择、逐例追加与续跑、简短汇总。 |
| tests/test_gnn_initialization.py | 用户已批准新增；25 个针对性实例，包括真实原生初始化、单次调用复用、失败前禁止进入 GNN/VNS、共享重构预算和失败见证一致性。 |
| results/tcp_event_v1/gnn_initialization/initialization.csv | 用户已批准新增；保留全部 158 行开发和复测记录，最终按每个排样最新尝试统计，不取历史最好值。 |
| results/tcp_event_v1/gnn_initialization/summary.md | 用户已批准新增；本报告。 |

本地 Git 根为 D:\pybullet_test\MRTA_GA，HEAD 为 0935ad8a723057084be190e31c6be4733ce3cb62，与任务书记录的远程 HEAD 不同；DRL 相关源文件原本未被该本地仓库跟踪。未执行 checkout、reset、clean 或提交，现有其他修改保留。

FixedTaskset、机器人资格、TCP_SCIENTIFIC_CONFIG_V1、TCP_SCOPE_V1、原生操作语义和调度规则均未修改。未修改 GNN 结构、特征、checkpoint、M1～M6；未重跑已有基线、教师生成或 GNN 训练；未读取教师最终路线参与构造。

## 实际测试结果

工作目录 D:\pybullet_test\MRTA_GA\DRL，解释器 D:\pybullet_test\.venv\Scripts\python.exe。

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=(Join-Path (Get-Location) 'src')
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider --disable-warnings tests/test_gnn_initialization.py tests/test_search_direction.py tests/test_scheduler_equivalence.py tests/test_interference_scheduler.py
```

最终同一次执行：125 passed，0 failed，73.09 秒。42 条提示为 Numba 既有 reflected-list 弃用提示；没有为本次任务升级依赖。

新增测试覆盖部分覆盖、重复覆盖、资格、合并和前缀稳定、两个方向、code=1/code=2/零操作死锁、死锁槽保留、完整覆盖、原生数组复用、真实小排样初始化、MRV 前段 owner 排除、失败停止，以及反馈重构最多一次和预算共享。

## 实测审计与失败分析

最终只采用同一搜索实现的 50 个最新结果。最后 35 个失败排样仅修正失败诊断后复测；35/35 的原生调用次数与此前同实现完全一致，搜索规则没有改变。全部 50 例的已记录最佳原子覆盖达到完整覆盖；成功的 15 例均执行完整验证，只有 FEASIBLE 行保存真实 Cmax。

初始化时间中位 6.442214 秒，最大 10.630478 秒；原生调用中位 3636.5 次，最大 5000 次。15 个成功初解的真实 Cmax 中位 12048.875848 秒，范围 7627.996872～15692.840330 秒。

35 个失败均有完整覆盖的实际 code=2 见证：29 例 Beam 耗尽，6 例达到原生评价预算，没有 60 秒超时、结构非法或数值异常。上面的逐例失败表记录每个排样对应的机器人、待提交操作和具体作业。BEAM_EXHAUSTED 表示本次保留分支耗尽，EVALUATION_LIMIT 表示两轮累计达到 5000 次；它们都不是物理不可行证明。

失败见证中有 POST 待提交的排样 21 例、WELD 11 例、MOVE 8 例、SETUP 2 例；同一排样可有多个机器人阻塞，因此这些分类可以重叠。调试证实的机制包括跨轨已提交 MOVE/WELD 阻塞焊接末端 POST，以及追加尾任务后出现新的原地 WAIT，从而使此前可行的部分路线不能继续。当前段选择、任务顺序、归属和方向的分支保留仍不足以可靠避开这些操作承诺冲突。

最终 50 例中，中间分支实际出现 code=1 共 41591 次、code=2 共 85826 次；这些是原生调用分支计数，不是排样数量。表中“初始冲突 0”指最终失败见证没有选取 code=1；并非没有发生或忽略初始冲突。NUMERIC_FAILURE 与结构非法计数均为零。

VALIDATION 实际运行数为 0。已实际调用 init-only --init-split validation 验证入口，在读取验证结果或运行任何验证排样前，以预期的 ValueError 拒绝执行：selected TRAIN cases must reach 50/50 FEASIBLE。该预期拒绝不计为测试失败，没有生成验证结果，也没有用 VALIDATION 调参。

## 最终判断

- 是否达到预定可行率：没有。TRAIN 只有 15/50（30%），未达到 50/50；100 例 VALIDATION 因前置要求未满足而没有启动，不能声称达到 95/100。
- 是否能独立构造完整 FEASIBLE 初始解：可以，已有 15 个真实排样成功，未调用其他初始化算法、教师路线或后续局部搜索；但可靠性不足。
- 初始化时间是否可接受：本次实测均在 60 秒内，最大 10.63 秒，时间不是主要问题。
- 是否可以正式接入：代码入口已接入严格 FEASIBLE 检查，失败会停止；当前实验结果不支持正式作为可靠主算法初始化投入使用。
- 实际问题：完整路线上的原生操作 DEADLOCK 仍普遍存在，当前小规模构造与反馈不能可靠解决。任务尚未完成验收，不能用代码和测试通过替代初始化实验成功。

三份获批准新增文件均位于 DRL 并按 tests/results 归类；CSV 约 32KB、测试约 19KB，本汇总小于 100KB，全部远低于 100MB。未新增 checkpoint 或大型中间文件。
