# GNN-VNS-BR 快速完整贪心初始化

只统计本轮5秒/最多32次评价的新记录；旧MRV Beam及局部修复结果全部保留在原CSV，不混入本轮可行率。
顺序：restricted_first → load_travel → spatial → randomized_insertion → 最多两次不同随机种子重启。
最多六个完整候选，找到第一个完整native_code=0、有限Cmax的方案立即返回，不优化初始Cmax。
最多保留两个code=1/2完整失败候选，复用首项修复和两层Insertion/Move；修复合计至多16次，计入原32次/5秒。
科学配置、任务切分、资格、原生TCP、GNN及M1～M6不变。没有前缀Beam扩展、额外认证、教师路线或训练。
计时包括数值工作空间和初始化；首次原生及现有构造工具编译使用微型排样预热，不计入单排样耗时。
P95采用numpy.percentile的95%线性分位数；TRAIN和VALIDATION选择沿用现有固定layout_id/seed。

| 指标 | TRAIN | VALIDATION |
|---|---:|---:|
| 实际排样数/目标 | 50/50 | 100/100 |
| 可行初始解数量 | 50 | 100 |
| 可行率 | 100.00% | 100.00% |
| 中位初始化时间(s) | 0.293606 | 0.278379 |
| P95初始化时间(s) | 0.384543 | 0.345633 |
| 最大初始化时间(s) | 0.473145 | 0.377335 |
| 原生评价次数中位数 | 3 | 3 |
| 最大原生评价次数 | 13 | 7 |
| 最大局部修复评价次数 | 7 | 1 |

## 失败状态与逐例原因

| 数据集 | DEADLOCK | 初始TCP冲突 | STRUCTURAL_INVALID | NUMERIC_FAILURE | TIME_LIMIT | EVALUATION_LIMIT |
|---|---:|---:|---:|---:|---:|---:|
| TRAIN | 0 | 0 | 0 | 0 | 0 | 0 |
| VALIDATION | 0 | 0 | 0 | 0 | 0 | 0 |

| split | layout_id | seed | 状态 | 实际失败位置及原因 |
|---|---|---:|---|---|

pending是下一项尚未提交的操作，不是已经确定的冲突因果对。
失败Cmax为空；DEADLOCK仅说明当前构造及有限候选未成功，不证明物理不可行。

## 验收判断

达到TRAIN 50/50与VALIDATION至少95/100。

## 本轮最终实现与验收证据

本轮验收通过：新算法在完整50例TRAIN中50/50可行，在唯一一次固定100例独立VALIDATION中100/100可行；所有返回方案都经过完整任务覆盖、资格和合并检查，原生native_code=0，Cmax有限。没有借用旧31个成功记录，没有运行后续GNN或VNS来恢复初始化。

### 构造与修复流程

1. 主入口仅尝试完整路线，固定顺序为restricted_first、load_travel、spatial、randomized_insertion；必要时再用两个不同随机种子进行randomized_insertion，总共最多六次构造。完整原生可行解一出现立即返回，不比较或继续优化初始Cmax。
2. 四种方法继续复用现有_construct_initial。spatial按每个原子的真实资格选择轨道和机器人，不能只检查轨道第一台机器人。它优先每轨一个合资格机器人；若资格要求另一机器人，则使用另一机器人。共享带可选轨任务保持一致归属，避免为负载均衡额外引入轨间交互。
3. spatial根据现有加工负载选择同向Y排序：重轨先外侧、轻轨先共享带，方向优先让焊缝端点远离对轨；距离用于同等空间优先级下的最近连接。这是现有spatial构造内的简单几何排序，不增加候选算法、调度器或新的神经网络。
4. code=1完整候选进入首项方向/位置修复及有限Insertion/Move，code=2进入有限Insertion/Move。下一待操作只作为候选作业，不解释成已识别的因果冲突对。中间code=1候选只有初始冲突数量减少时才继续保留；code=2依据原生已提交进度保留少量分支。
5. 最多两个不同完整失败根，最多两层、合计最多16次修复原生调用，全部计入32次/5秒。先检查初始冲突，使其未消耗的名额可供后续死锁根使用。禁止Swap、递归重构、前缀Beam、GNN推理、独立认证和额外大预算。
6. run_gnn_vns_br在进入模型与VNS之前要求完整FEASIBLE、native_code=0和有限Cmax。成功State携带本次原生操作数组；evaluate命中缓存，schedule_result只封装现有结果，不重复调度。

### 实际修改文件及关键函数

| 文件（相对DRL） | 修改 |
|---|---|
| src/mrta_search/gnn_vns_br.py | initialize_feasible切换为快速完整贪心多起点；删除_initial_extensions和_select_initial_beam；_construct_initial修正spatial资格与交互排序并加入截止时间检查；_initial_repair_candidates及_repair_deadlocked_initial_state支持code=1/2共享有限修复；run_gnn_vns_br保留并加强成功检查。 |
| scripts/run_gnn_vns_br.py | 新增--init-rerun-all；_fast_initialization_rows排除旧60秒/5000次记录；预热已有构造/原生工具；实验默认5秒/32次，并更新新算法统计、P95和准入。 |
| tests/test_gnn_initialization.py | 替换废弃Beam专用测试，验证四构造完整覆盖、非对称资格、合并与方向、首个可行立即返回、六起点及不同重启种子、共享预算与截止时间、code=1/2真实恢复、历史记录隔离及重跑追加。 |
| results/tcp_event_v1/gnn_initialization/initialization.csv | 原213行完整保留，追加250行本轮真实实验记录，未改原字段或表头。 |
| results/tcp_event_v1/gnn_initialization/summary.md | 更新本轮新算法统计及最终交付证据。 |

未修改固定任务集、切分边界、资格矩阵、TCP调度器/SD/DD/操作语义、GNN网络/特征/checkpoint、训练数据及M1～M6；未重跑WAG/HGA/教师实验。未新增文件、配置、哈希、协议、报告目录或诊断CSV。

### 数据与实验执行顺序

TRAIN仍为原有50个layout_id及seed；VALIDATION仍使用原有固定选择方法及seed=20261129。已按现有选择函数逐项核对，50个TRAIN和100个VALIDATION的ID/seed、完整覆盖、有限Cmax和预算均一致。

本轮TRAIN开发中保留三次完整50例尝试：直接复用旧贪心的首轮0/50；降低spatial轨内交互后14/50；加入轻轨共享带优先与重轨外侧优先的同向排序后50/50。三轮记录全部保留。最终表只采用最后一轮完整50例，未逐例挑选不同版本的最好结果，也未复用旧算法31例成功。

在最终TRAIN达到50/50之后冻结算法，才运行一次固定100例VALIDATION，结果100/100；验证期间没有调参、改算法、重抽样或更换失败样本。CSV共463行：原213行加本轮150条TRAIN开发记录及100条VALIDATION记录。

### 最终速度与修复使用情况

TRAIN中位0.293606秒、P95为0.384543秒、最大0.473145秒；原生评价中位3次、最大13次，局部修复最大7次。48例完整贪心直接返回，2例通过Insertion恢复。

VALIDATION中位0.278379秒、P95为0.345633秒、最大0.377335秒；原生评价中位3次、最大7次，局部修复最大1次。99例完整贪心直接返回，1例通过Insertion恢复。

因此两组均满足中位≤2秒、P95≤3秒、硬上限5秒及原生评价≤32次目标。计时包含工作空间构建及初始化，按任务书排除一次性微型排样预热的JIT编译。CSV中的completed_posts保留为失败候选的进度诊断，不是最终成功时间线的POST总数，也不参与成功判据。

### 实际命令与测试结果

工作目录为D:\pybullet_test\MRTA_GA\DRL，始终使用指定解释器。

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=(Join-Path (Get-Location) 'src')
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider --disable-warnings tests/test_gnn_initialization.py tests/test_search_direction.py tests/test_scheduler_equivalence.py tests/test_interference_scheduler.py
```

最终代码实际测试结果：139 passed、0 failed、63.29秒；55条提示来自Numba现有reflected-list用法的弃用提示。测试包含真实原生code=1首项方向修复，以及真实code=2整段Move恢复；两者都验证完整覆盖、native_code=0和结果复用。

```powershell
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B scripts/run_gnn_vns_br.py init-only --dataset scale1000 --init-split train --init-rerun-all --init-time-limit 5 --init-evaluations 32 --init-workers 1
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B scripts/run_gnn_vns_br.py init-only --dataset scale1000 --init-split validation --init-time-limit 5 --init-evaluations 32 --init-workers 1
```

### 未解决问题

最终新算法的50例TRAIN与100例VALIDATION中没有失败layout_id，DEADLOCK、初始TCP冲突、STRUCTURAL_INVALID、NUMERIC_FAILURE、TIME_LIMIT和EVALUATION_LIMIT最终均为0。旧算法及开发中失败的真实记录继续保留在CSV中，但不计入最终新算法可行率。

初始化只提供完整可行起点，不以初始Cmax最优为目标；后续GNN/VNS结构及优化流程保持原样，本阶段未运行这些后续实验。所有改动均在已有DRL文件内，单个文件均远小于100MB。
