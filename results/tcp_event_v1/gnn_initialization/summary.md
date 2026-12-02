# GNN-VNS-BR 原生可行初始化实验

仅运行 MRV 连续合并段 Beam 初始化与两层 Insertion/Move 局部修复；不运行 VNS、教师算法或 GNN 训练。
配置：TCP_SCIENTIFIC_CONFIG_V1 / TCP_SCOPE_V1 / NATIVE_TCP_OPERATION_EVENT_V1。
Beam=3，优先父焊缝=2，每状态原生候选上限=8；每例预算见 CSV。
旧的父焊缝优先级重构已替换。最多两个完整死锁根；每根第一层最多8次、第二层最多2×4次，总修复至多32次，计入原5000次/60秒。
耗时包含数值工作空间构建和初始化，首次原生编译在计时前预热。
TRAIN 复用 wag_vns_50.csv 的 50 个 layout_id 与 seed，仅读取选择字段。
VALIDATION 按原子任务数与 layout_id 排序分十个等频层，每层取十个固定分位数；seed=20261129。
同一排样的多次尝试逐行保留；下表使用每个 (split, layout_id, seed) 的最后一次尝试。

| 数据集 | 完成/目标 | FEASIBLE | DEADLOCK | 初始冲突 | 结构非法 | 数值异常 | 可行率 | 中位时间(s) | 最大时间(s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TRAIN | 50/50 | 31 | 15 | 4 | 0 | 0 | 62.00% | 3.3742 | 8.1351 |
| VALIDATION | 0/100 | 0 | 0 | 0 | 0 | 0 | — | — | — |

TRAIN 可行初解真实 Cmax：中位 11775.360083s，范围 [7627.996872, 15692.840330]s；原生调用中位 2322 次。

## 局部修复记录

原有成功记录复用 15 例；本轮通过局部修复恢复 16 例。
纯Insertion恢复 3 例；纯Move恢复 11 例；两类操作组合恢复 2 例。
修复成功仍属于初始化内部，不运行主算法后续GNN/VNS。CSV新增两个尾列，历史数据行及其原字段保持原样。
pending仅为下一项尚未提交的操作，不代表已识别出冲突因果对。

## 逐例失败

| split | layout_id | seed | 状态 | 原子覆盖 | 直接原因 |
|---|---|---:|---|---:|---|
| train | scale_train_0511 | 20261129 | DEADLOCK | 188/188 | BEAM_EXHAUSTED; native_code=2; covered=188/188; pending=R1:POST:P18-W03-S01::seg_000; repair_evaluations=0; repair_roots=2 |
| train | scale_train_1730 | 20261129 | INFEASIBLE | 177/177 | BEAM_EXHAUSTED; native_code=1; covered=177/177; pending=R1:SETUP:P02-W07-S01::seg_000, R2:SETUP:P11-W01-S01::job_006_012, R3:SETUP:P13-W12-S01::seg_000, R4:SETUP:P04-W01-S01::job_006_012; repair_evaluations=0; repair_roots=0 |
| train | scale_train_1070 | 20261129 | DEADLOCK | 180/180 | BEAM_EXHAUSTED; native_code=2; covered=180/180; pending=R1:WELD:P12-W02-S01::seg_000; repair_evaluations=32; repair_roots=2 |
| train | scale_train_2702 | 20261129 | DEADLOCK | 173/173 | BEAM_EXHAUSTED; native_code=2; covered=173/173; pending=R3:POST:P24-W01-S01::seg_000; repair_evaluations=30; repair_roots=2 |
| train | scale_train_2157 | 20261129 | INFEASIBLE | 168/168 | BEAM_EXHAUSTED; native_code=1; covered=168/168; pending=R1:SETUP:P06-W01-S01::seg_000, R2:SETUP:P06-W04-S01::job_002_005, R3:SETUP:P07-W01-S01::job_000_012, R4:SETUP:P11-W04-S01::job_000_005; repair_evaluations=0; repair_roots=0 |
| train | scale_train_1559 | 20261129 | DEADLOCK | 170/170 | BEAM_EXHAUSTED; native_code=2; covered=170/170; pending=R1:POST:P19-W04-S01::seg_000; repair_evaluations=32; repair_roots=2 |
| train | scale_train_1813 | 20261129 | DEADLOCK | 169/169 | BEAM_EXHAUSTED; native_code=2; covered=169/169; pending=R1:WELD:P01-W04-S01::seg_000, R3:WELD:P14-W05-S01::seg_000; repair_evaluations=32; repair_roots=2 |
| train | scale_train_0784 | 20261129 | INFEASIBLE | 166/166 | BEAM_EXHAUSTED; native_code=1; covered=166/166; pending=R1:SETUP:P03-W02-S01::job_000_006, R2:SETUP:P03-W02-S01::job_006_012, R3:SETUP:P13-W01-S01::seg_000, R4:SETUP:P14-W04-S01::seg_000; repair_evaluations=0; repair_roots=0 |
| train | scale_train_1453 | 20261129 | DEADLOCK | 165/165 | BEAM_EXHAUSTED; native_code=2; covered=165/165; pending=R2:POST:P01-W04-S01::seg_000; repair_evaluations=0; repair_roots=2 |
| train | scale_train_2963 | 20261129 | DEADLOCK | 160/160 | BEAM_EXHAUSTED; native_code=2; covered=160/160; pending=R2:POST:P19-W01-S01::seg_000; repair_evaluations=28; repair_roots=2 |
| train | scale_train_0859 | 20261129 | INFEASIBLE | 157/157 | BEAM_EXHAUSTED; native_code=1; covered=157/157; pending=R1:SETUP:P15-W02-S01::seg_000, R2:SETUP:P08-W01-S01::job_006_012, R3:SETUP:P13-W01-S01::job_000_012, R4:SETUP:P11-W01-S01::seg_000; repair_evaluations=0; repair_roots=0 |
| train | scale_train_2589 | 20261129 | DEADLOCK | 167/167 | BEAM_EXHAUSTED; native_code=2; covered=167/167; pending=R1:WELD:P16-W03-S01::seg_000, R2:POST:P23-W02-S01::seg_000; repair_evaluations=30; repair_roots=2 |
| train | scale_train_0254 | 20261129 | DEADLOCK | 150/150 | BEAM_EXHAUSTED; native_code=2; covered=150/150; pending=R1:WELD:P11-W09-S01::seg_000, R4:POST:P14-W04-S01::job_000_005; repair_evaluations=32; repair_roots=2 |
| train | scale_train_2592 | 20261129 | DEADLOCK | 147/147 | BEAM_EXHAUSTED; native_code=2; covered=147/147; pending=R4:WELD:P13-W01-S01::seg_000; repair_evaluations=0; repair_roots=2 |
| train | scale_train_2991 | 20261129 | DEADLOCK | 148/148 | BEAM_EXHAUSTED; native_code=2; covered=148/148; pending=R2:POST:P03-W02-S01::seg_000; repair_evaluations=32; repair_roots=2 |
| train | scale_train_2062 | 20261129 | DEADLOCK | 146/146 | BEAM_EXHAUSTED; native_code=2; covered=146/146; pending=R3:MOVE:P22-W01-S01::seg_000; repair_evaluations=30; repair_roots=2 |
| train | scale_train_2051 | 20261129 | DEADLOCK | 138/138 | BEAM_EXHAUSTED; native_code=2; covered=138/138; pending=R3:WELD:P04-W05-S01::seg_000; repair_evaluations=30; repair_roots=2 |
| train | scale_train_0706 | 20261129 | DEADLOCK | 125/125 | BEAM_EXHAUSTED; native_code=2; covered=125/125; pending=R3:MOVE:P08-W03-S01::seg_000; repair_evaluations=30; repair_roots=2 |
| train | scale_train_2921 | 20261129 | DEADLOCK | 154/154 | BEAM_EXHAUSTED; native_code=2; covered=154/154; pending=R2:POST:P09-W02-S01::seg_000; repair_evaluations=0; repair_roots=2 |

## 验收判断

尚未完成验收：TRAIN 未达到 50/50 或 VALIDATION 尚未完成/未达到 95/100。
DEADLOCK 仅表示本次构造在预算内失败，不能解释为该排样物理上不存在可行解。
失败行 Cmax 留空；没有使用后续局部搜索的成功替代初始化成功。

## 本轮交付：有限回溯与整段重新分配

本轮未新增文件。只修改现有初始化源码、原测试文件、运行脚本，并更新现有 CSV 与本汇总。旧 `_initial_priority_parents` 优先级重构和递归再次初始化已删除，没有与局部修复叠加。

### 修改函数及执行流程

| 文件（相对 DRL） | 函数 | 实际修改 |
|---|---|---|
| src/mrta_search/gnn_vns_br.py | `_initial_repair_candidates` | 由 `_initial_pending` 提取下一待处理作业；优先向后插入1～3位，也允许少量向前位置；Move仅移动整个连续合并段到共同资格允许的机器人。方向随作业移动，反向作为同一插入候选。 |
| 同上 | `_initial_repair_candidates` | 复用 `_materialize_segments`、`_materialize_directions`、`_insert_fixed_oriented` 与 `_merge_fixed_arrays`；完整验证后，以现有精确初始TCP位置判定剔除不可能候选，再按同轨优先、几何交互与路线增量筛选。有限名额优先覆盖不同待处理作业和接收机器人，避免同一作业多个位置占满预算。 |
| 同上 | `_repair_deadlocked_initial_state` | 第一层最多8个候选；第二层从新的DEADLOCK中保留进度较好的至多2个，每个最多4个候选。最多两层、每根16次、每排样至多两个根/32次实际原生调用。Insertion先于Move评价，发现完整原生code=0立即返回。 |
| 同上 | `_initial_deadlock_progress`、`_select_initial_beam` | 复用已完成原子量、POST与操作进度排序，不使用DEADLOCK不存在的Cmax；移除旧重构专用排序，保留原MRV Beam主体及死锁前缀槽。 |
| 同上 | `initialize_feasible` | 收集最多两个完整DEADLOCK根；出现完整死锁后最多预留32次原有预算用于局部修复。所有修复共用原绝对截止时间、原5000次总预算及原路线缓存；不完整状态继续原构造，只有完整native_code=0才成功。 |
| scripts/run_gnn_vns_br.py | `_run_initialization_case`、`_update_initialization_summary` | 成功同时检查FEASIBLE、native_code=0及有限Cmax；原CSV尾部增加repair_evaluations、repair_operation两列，记录实际修复调用数和操作链；继续使用既有init-only/续跑入口。 |
| tests/test_gnn_initialization.py | 局部修复相关测试 | 在原文件补充覆盖、资格、重新合并、方向对应、新父状态待操作、两层/两根/预算/缓存、成功条件及真实原生恢复测试；替换仅属于已删除弱重构机制的旧测试。 |

没有改变 FixedTaskset、焊缝边界、资格矩阵、科学配置、TCP调度器、HGA/WAG求解过程、GNN/checkpoint或M1～M6定义。初始化修复只复用静态路线工具，没有调用后续GNN/VNS。`_initial_pending` 仅提供下一待操作，不是冲突因果对；本轮没有新增冲突对诊断协议、独立调度器或认证。

### 原有成功记录及本轮恢复数量

原158条历史数据行及其原字段完整保留；只扩展CSV表头的两个尾列，旧行对应新指标为空。原15个成功排样没有新增运行行，最新FEASIBLE记录及Cmax原样复用；配置、几何和原生调度规则未改。按任务要求，没有重新测量这15例。

首先按指定入口重跑原35例失败，再仅重试剩余19例；另保留一个开发试跑行。CSV现有213行，全部55条新增尝试都属于原35个失败排样，没有更换layout_id或seed，没有读取教师最终路线。最终按每个排样的最新记录统计，不取其历史最优Cmax。

原35例中独立恢复16例，最终TRAIN为31/50（62%）：

| 成功操作链 | 恢复数 |
|---|---:|
| INSERTION | 3 |
| MOVE | 9 |
| MOVE > MOVE | 2 |
| MOVE > INSERTION | 1 |
| INSERTION > MOVE | 1 |

因此纯Insertion为3例、纯Move为11例、两类组合为2例。若按“参与恢复”计数，Insertion参与5例、Move参与13例，组合会同时计入，不能相加作为恢复总数。

第二次仅重试剩余19例没有增加成功数量。旧15例和本轮已恢复16例均没有在这次重试中再次运行。

### 时间与原生评价次数

| 统计范围 | 中位时间(s) | 最大时间(s) | 原生调用中位数 | 最大原生调用 |
|---|---:|---:|---:|---:|
| 本轮原35个失败排样的最新尝试 | 2.550570 | 7.390989 | 2090 | 2871 |
| TRAIN全部50条最新记录（包含复用的15条历史成功记录） | 3.374165 | 8.135139 | 2322 | 4539 |

原35例最新尝试中，局部修复调用中位5次、最大32次，合计411次；这些调用已经包含在各行native_evaluations中。所有新尝试均低于60秒/5000次，未因修复重新获得预算。首次微型原生内核编译在排样计时外预热，排样计时包含工作空间构建；首个涉及新路线工具的实测仍包含相关编译开销。

CSV的covered_atoms、completed_posts为构造/修复中记录的最大进度，不代表失败已经完成调度，也不作为成功判据。成功必须同时经过完整覆盖/资格检查、原生code=0和有限Cmax，并保留本次原生操作数组供schedule_result直接封装。

### 真实原生恢复集成验证

优先检查的 `scale_train_1730` 没有恢复：本次保留构造路径的完整候选为code=1，且没有完整code=2根，因此不会冒充DEADLOCK进入局部修复。之前WAG的可恢复路线不能代替当前GNN构造路线。

随后在其他当前GNN失败案例中得到16例实际恢复，例如 `scale_train_1646` 经Move、5次修复调用恢复，原生Cmax=9331.411602s；`scale_train_2930` 经Insertion、1次修复调用恢复，Cmax=9932.065287s；`train_60` 经Move>Insertion恢复，`scale_train_0427` 经Insertion>Move恢复。这些都是初始化内部真实完整原生FEASIBLE结果，没有后续VNS，也没有重复调度认证。

测试还包含一个真实原生小集成例：同轨两个完整任务先原生评价为code=2，整段Move后原生code=0，完整覆盖及资格合法；再调用evaluate命中同一缓存State、schedule_result仅封装操作数组，原生调用计数不变。该小测试仅验证算子与内核集成，不计入TRAIN/VALIDATION可行率。

### 剩余19例的实际失败范围

上方逐例表给出每个失败layout_id、原生返回码、待操作作业、修复调用和根数量。全部19例的搜索结束原因为BEAM_EXHAUSTED；EVALUATION_LIMIT=0、STRUCTURAL_INVALID=0、NUMERIC_FAILURE=0。候选数量或两层修复用尽不等于总5000次预算耗尽，也不表示排样物理不可行。

1. **4例完整候选初始TCP冲突（code=1）**：`scale_train_1730`、`scale_train_2157`、`scale_train_0784`、`scale_train_0859`。原构造Beam已耗尽，未产生完整code=2根；没有把初始冲突当作死锁，也没有恢复旧优先级重构。
2. **4例完整DEADLOCK但筛选后没有可进入原生评价的局部候选**：`scale_train_0511`、`scale_train_1453`、`scale_train_2592`、`scale_train_2921`。已复核各自两个根，候选列表均为空、不是把缓存命中误计为零调用。其待操作分别为R1的POST、R2的POST、R4的WELD、R2的POST；在指定作业、位置、资格及初始TCP约束下，本轮生成的Insertion/Move没有合法候选。这不证明其他任务调整无解。
3. **11例有合法候选但两层局部修复仍未找到FEASIBLE**：`scale_train_1070`、`scale_train_2702`、`scale_train_1559`、`scale_train_1813`、`scale_train_2963`、`scale_train_2589`、`scale_train_0254`、`scale_train_2991`、`scale_train_2062`、`scale_train_2051`、`scale_train_0706`。各自实际修复28～32次，仍有原生code=2；未扩大根数量、回溯深度或总预算。

pending只说明这些路线当前尚未提交的操作。这里没有据此声称找到了阻塞机器人对，也没有把失败归结为不存在其他可行物理路线。

### 实际测试命令与结果

工作目录为D:\pybullet_test\MRTA_GA\DRL，解释器为D:\pybullet_test\.venv\Scripts\python.exe。

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=(Join-Path (Get-Location) 'src')
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider --disable-warnings tests/test_gnn_initialization.py tests/test_search_direction.py tests/test_scheduler_equivalence.py tests/test_interference_scheduler.py
```

最终实际执行：130 passed、0 failed、60.04秒；51条提示来自Numba使用现有reflected-list用法的弃用提示。原初始化测试文件共30个实例，覆盖本轮全部必要结构与预算要求，并实际运行真实原生恢复；没有新测试框架。

### 最终验收判断

TRAIN从既有15/50提高到31/50，原35个失败恢复16个，尚未达到50/50。按任务书，VALIDATION没有运行，仍是0/100，不能声称达到95/100。当前有限修复在真实排样中有效，但可靠性仍不足，任务尚未通过最终验收，不能以测试通过或个别局部恢复代替总体成功。

本轮没有新增文件、checkpoint、诊断CSV、报告目录、哈希或协议；所有改动及结果均位于现有DRL分类目录，单个文件均远小于100MB。
