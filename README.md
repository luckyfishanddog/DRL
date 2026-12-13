# 双滑轨四机器人焊缝分配与排序

**主算法：GNN 初始化 → 传统 VNS-6 优化 → 原生 TCP 调度评价。** 本文件兼作项目文件清单；先读主线导航，再按需展开详细清单。

运行环境：`D:\pybullet_test\.venv\Scripts\python.exe`，工作目录：`D:\pybullet_test\MRTA_GA\DRL`。新增文件前先询问用户是否必要；确需新增时放在 DRL 内对应分类目录，单文件严格小于 100,000,000 字节。本次整理只移动和修改已有文件，没有新增清单、模型、训练数据或实验记录。

## 主线导航

| 阅读顺序 | 文件 | 职责与后续调用 |
|---|---|---|
| 1 | [run_gnn_training_depth.py](scripts/run_gnn_training_depth.py) | 当前三层 GAT 的训练、层数比较、验证与加载入口；复用训练流水线及 Cmax-Rank 目标 |
| 2 | [run_hga_k2_0p5m_train.py](scripts/run_hga_k2_0p5m_train.py) | HGA-K5 教师、AssignmentGAT 训练、数据读取与检查点加载的共享流水线；文件名虽含 K2，现有 K5 阶段仍在此 |
| 3 | [run_k5_cmax_rank_gnn.py](scripts/run_k5_cmax_rank_gnn.py) | Cmax-Rank 标签、排序损失、旧两层对照；被三层训练入口复用 |
| 4 | [gnn_vns_br.py](src/mrta_search/gnn_vns_br.py) | AssignmentGAT、关系图、State、FixedWorkspace；历史模块名保留，旧瓶颈搜索已不在其中 |
| 5 | [traditional_vns.py](src/mrta_search/traditional_vns.py) | GNN 分配候选、路线初始化、可行性修复、VNS-4/VNS-6；调用共享工作区及原生评价 |
| 6 | [fixed_taskset.py](src/mrta_reference/fixed_taskset.py) | 固定原子任务生成、资格继承、连续任务强制合并 |
| 7 | [tcp_scheduler.py](src/mrta_reference/tcp_scheduler.py) | 连续时间 TCP 干涉、操作级派工、S3a 候选仲裁、原生时间线 |
| 8 | [model.py](src/mrta_reference/model.py)、[geometry.py](src/mrta_reference/geometry.py)、[scope.py](src/mrta_reference/scope.py) | 任务与配置类型、几何和资格约束、评价范围标识 |

当前默认网络是**三层 Cmax-Rank AssignmentGAT**（hidden=64、heads=4、残差、LayerNorm、dropout=0.1），依据已有[层数实验报告](results/tcp_event_v1/gnn_training_depth/report.md)。主权重为 [selected_cmax_rank.pt](models/selected_cmax_rank.pt)。旧 `assignment_gat2.pt` 是两层对照，不应按目录里的 “k5” 误认为网络有五层；K5 指教师 HGA 的评价设置。

训练学习任务分配概率；完整任务归属经过路线构造、方向处理、连续原子合并和原生 TCP 评价，再进入传统 VNS。共享状态路线等变体是初始化研究分支，不替代 VNS。默认预算常量位于 `traditional_vns.py`：VNS-6 为 1000 轮，每轮评价预算 24；具体实验仍以入口传参为准。

```mermaid
flowchart TD
    D["已有排样 JSONL"] --> F["fixed_taskset.py：固定原子任务"]
    T["HGA-K5 教师 CSV"] --> P["run_hga_k2_0p5m_train.py：训练公共流程"]
    P --> R["run_k5_cmax_rank_gnn.py：Cmax 排序监督"]
    R --> G["run_gnn_training_depth.py：三层模型"]
    F --> A["gnn_vns_br.py：任务图与 AssignmentGAT"]
    G --> A
    A --> I["traditional_vns.py：分配与路线初始化"]
    I --> V["traditional_vns.py：VNS-6"]
    I --> S["FixedWorkspace / tcp_scheduler.py：原生评价"]
    V --> S
    S --> O["状态、Cmax、四机完工时间、操作时间线"]
```

### 只查看现状的命令

以下命令从 DRL 执行，不启动训练或正式实验。部分其他脚本的 `summary` 阶段会写报告，因此不能笼统当作只读命令。

```powershell
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -X utf8 scripts/run_gnn_training_depth.py --stage status
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -X utf8 scripts/run_hga_k2_0p5m_train.py --stage k5-summary
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -X utf8 scripts/run_fixed_taskset_experiment.py summary
```

三层模型加载使用 `run_gnn_training_depth.model_worker_init(path=...)`，显式传入 `models/selected_cmax_rank.pt`。不传路径时加载 `results/tcp_event_v1/gnn_training_depth/models/selected_cmax_rank.pt`；本次读取检查发现两者与确认目录选定权重的参数一致。`run_hga_k2_0p5m_train._assignment_worker_init()` 仍是两层模型入口。

## 目录分类与归档结果

2026-12-13 整理时共 401 个文件、约 1.19 GB；其中 74 个 Python 文件（src 32、入口 24、测试 14、几何工具 3、历史诊断工具 1）。单文件均小于 100 MB，最大文件为 `teachers_003.csv`，99,977,236 字节。归档后文件总数不变，`scripts/` 直接入口由 24 个减为 19 个，其余 5 个进入 `scripts/archive/`。

| 目录／文件 | 保存内容 | 使用者 |
|---|---|---|
| `src/mrta_search/` | 主算法、通用方向工具、路线解码研究组件 | GNN 入口与对应测试 |
| `src/mrta_reference/` | 共同模型、固定任务、TCP 内核、Python oracle 与认证 | 主算法、基线、精确工具 |
| `src/mrta_baselines/` | HGA、WAG、ITLFOA 及主算法复用的数值工具 | 教师生成、对照、主算法工作区 |
| `src/mrta_exact/` | 微型枚举、连续时间 MILP 与下界 | 精确对照及测试 |
| `src/mrta_data/` | Excel 导入和历史数据划分工具 | 数据工具及测试；不是当前 JSONL 训练的必经入口 |
| `scripts/` | 主线、对照和近期初始化分支入口 | 按详细入口表选用 |
| `scripts/archive/` | 5 个历史间距／TCP-GI／ITLFOA 对照入口 | 追查历史实验时按新路径直接运行 |
| `data/`、`weld_data/` | 排样、历史数据、Excel 与几何读取工具 | 训练、评价、几何图工具 |
| `models/` | 主权重与各研究分支权重 | 推理／验证加载 |
| `experiments/` | GNN 训练历史、初始化／VNS 验证、分支教师 | 对应入口读取或续跑 |
| `results/` | 基线、教师分片、层数实验和历史诊断 | 训练输入、对照与报告 |
| `docs/`、`docs/archive/` | 现行约束说明与历史报告 | 人工阅读 |
| `references/` | 两篇本地基线论文 PDF | 人工核对文献 |
| `tests/` | 现有回归测试 | pytest；主程序不调用 |
| `README.md`、`pyproject.toml`、`.gitignore` | 导航、包依赖与测试配置、缓存忽略规则 | 人工阅读／Python 工具 |
| `__pycache__/`、`.pytest_cache/` | 既有运行缓存 | Python／pytest；不作为研究输入 |

本次实际归档的已有文件：5 个脚本见“历史入口”表；`docs/FIXED_EUCLIDEAN_SPLIT_EXPERIMENT.md` 移入 `docs/archive/`。归档脚本已调整 DRL 根目录与依赖查找，相关测试同步更新。共享脚本和被读取的数据保留原路径。

## 源码文件清单

以下“依赖”指主要直接本地依赖，包含函数内部导入；外部库省略。包的 `__init__.py` 会再导出其他模块，部分导入是运行时发生的，不能只凭文件名判定是否可删除。

<details>
<summary>展开：搜索包 6 个文件</summary>

路径前缀：`src/mrta_search/`。

| 文件 | 做什么 | 主要依赖 |
|---|---|---|
| `gnn_vns_br.py` | 图特征、关系 GAT、AssignmentGAT、状态与评价工作区 | `hga.py`、`wag_vns.py`、`fixed_taskset.py`、`model.py`、`scope.py`、`tcp_scheduler.py` |
| `traditional_vns.py` | 归一化、分配采样、固定路线／联合插入／HG-TSD 初始化、VNS-4/6 | `gnn_vns_br.py`、`common.py`、`hga.py`、`wag_vns.py`、`model.py`、`tcp_scheduler.py` |
| `direction.py` | 固定路线下兼顾初始可行性的方向优化 | `geometry.py`、`model.py`、`solution.py` |
| `per_robot_route_decoder.py` | 逐机器人、共享状态、联合路线指针网络及加载工具 | torch 等外部库；无直接本地模块导入 |
| `cmaxrank_fixed_route.py` | 固定 GNN 归属，优化顺序／方向并形成路线教师 | `hga.py`、`per_robot_route_decoder.py`、`traditional_vns.py` |
| `__init__.py` | 搜索包的公共导出 | `direction.py` |

</details>

<details>
<summary>展开：共同模型、数据、基线、精确工具</summary>

| 文件（相对 src/） | 做什么 | 主要依赖 |
|---|---|---|
| `mrta_reference/model.py` | 科学配置、机器人／焊缝／路线／操作／结果类型 | `provenance.py`、`scope.py` |
| `mrta_reference/geometry.py` | 合法拆分、资格、方向 DP、连续几何干涉 | `model.py` |
| `mrta_reference/fixed_taskset.py` | 唯一原子任务切分与连续合并规则 | `geometry.py`、`model.py` |
| `mrta_reference/solution.py` | 解规范化、作业映射、官方指标 | `fixed_taskset.py`、`geometry.py`、`model.py` |
| `mrta_reference/tcp_scheduler.py` | 正式原生 TCP 内核、派工、候选仲裁 | `scope.py`，以及函数内的 `model.py`、`solution.py`、`wag_vns.py` |
| `mrta_reference/scheduler.py` | Python reference、模板、原生适配、超时评价工具 | `dispatch_recovery.py`、`geometry.py`、`model.py`、`scope.py`、`solution.py`、`direction.py`、`wag_vns.py` |
| `mrta_reference/dispatch_recovery.py` | 独立 Python 工具的确定性派工轨迹 | `model.py` |
| `mrta_reference/certifier.py` | 独立检查覆盖、资格、操作语义、连续干涉 | `fixed_taskset.py`、`geometry.py`、`model.py` |
| `mrta_reference/oracle.py` | 微型调度枚举 oracle | `geometry.py`、`model.py`、`scheduler.py` |
| `mrta_reference/candidate.py` | 规范候选动作应用与去重 | `geometry.py`、`model.py`、`solution.py` |
| `mrta_reference/scope.py` | 正式任务域与结果身份 | `model.py`、`provenance.py` |
| `mrta_reference/provenance.py` | 已有源码来源与 Git 信息检查 | 标准库；保留已有安全措施 |
| `mrta_reference/__init__.py` | 共同模型及工具公共导出 | 本包 model、geometry、solution、candidate、scheduler、certifier、oracle、scope、provenance |
| `mrta_baselines/common.py` | 共同评价、状态、预算／调用计数、结果遥测 | reference 的 model、geometry、scheduler、scope、solution、certifier、tcp_scheduler；`wag_vns.py`、`direction.py` |
| `mrta_baselines/hga.py` | HGA 教师／对照；主算法还复用工作区、连续合并与插入工具 | `common.py`、`wag_vns.py`、reference 的 fixed_taskset、geometry、model、scope、solution、tcp_scheduler |
| `mrta_baselines/wag_vns.py` | WAG 对照、数值模板、路线构造和原生调度适配 | `common.py`、reference 的 fixed_taskset、geometry、model、scope、solution、tcp_scheduler |
| `mrta_baselines/itlfoa_inner.py` | 文献 ITLFOA 内层搜索和任务级串行解码 | `hga.py`、`wag_vns.py`、reference 的 fixed_taskset、geometry、model、tcp_scheduler |
| `mrta_baselines/__init__.py` | 对照算法公共导出 | `common.py`、`hga.py`、`wag_vns.py` |
| `mrta_exact/gurobi_milp.py` | 分配、合并、路线、方向和连续 TCP 的约束生成 MILP | `fixed_taskset.py`、`model.py`、`tcp_scheduler.py` |
| `mrta_exact/solver.py` | 微型任务域的枚举精确求解 | `lower_bounds.py`、`scheduler.py`（exact 包）、reference 的 certifier、geometry、model、scheduler、solution |
| `mrta_exact/scheduler.py` | 精确工具使用的操作模板调度 | reference 的 `model.py` |
| `mrta_exact/lower_bounds.py` | 加工量与资格负载下界 | reference 的 `geometry.py`、`model.py`、`scope.py` |
| `mrta_exact/__init__.py` | 精确工具公共导出 | 本包 lower_bounds、scheduler、solver |
| `mrta_data/platform_instances.py` | Excel 发现、读取、验证、几何元数据及数据集导入 | `dataset_split.py`、reference 的 geometry、model |
| `mrta_data/dataset_split.py` | 历史数据划分、角色与求解器访问检查 | 标准库 |
| `mrta_data/__init__.py` | 数据适配工具公共导出 | `platform_instances.py` |

</details>

## 24 个入口脚本清单

为压缩重复路径，下表使用六个明确别名：

- **P** = `scripts/run_hga_k2_0p5m_train.py`（训练公共流水线）。
- **E** = `scripts/run_fixed_taskset_experiment.py`（固定任务、CSV 和基线公共工具）。
- **K** = `scripts/run_hga_tcp_candidate_cap_2_validation_100.py`（HGA 参数、数据选择和进程公共工具）。
- **C** = `scripts/run_hga_revised_k5_validation.py`（配对比较和指标工具）。
- **R** = `scripts/run_k5_cmax_rank_gnn.py`（Cmax 排序目标和 CSV 工具）。
- **W** = `scripts/run_wag_vns_s3a_validation.py`（WAG 教师与对照）。

### 主线及共同对照入口（scripts/）

| 文件 | 用途／阶段 | 调用哪些本地文件 |
|---|---|---|
| `run_gnn_training_depth.py` | 当前三层训练、深度诊断、确认实验、验证；`--stage status` 查看状态 | P、C、R；`gnn_vns_br.py`、`traditional_vns.py` |
| `run_hga_k2_0p5m_train.py`（P） | K5 教师、两层基础模型、验证；`k5-teachers/k5-train/k5-validate/k5-all/k5-summary` | E、K；训练阶段函数内使用 W；`hga.py`、`gnn_vns_br.py`、`traditional_vns.py` |
| `run_k5_cmax_rank_gnn.py`（R） | 旧两层 Cmax-Rank 训练及验证；三层训练复用排序监督 | P、C；`gnn_vns_br.py`、`traditional_vns.py` |
| `run_hga_revised_k5_validation.py`（C） | HGA-K5 VALIDATION 与 GNN 配对比较 | P、E、K；`mrta_baselines` |
| `run_hga_revised_test.py` | HGA-Revised/K5/K10 的 TEST 对照 | P；`hga.py` |
| `run_wag_vns_s3a_validation.py`（W） | WAG 原算法、WAG 教师 GNN、VNS-4/6 对照 | P；`wag_vns.py`、`model.py`、`gnn_vns_br.py`、`traditional_vns.py` |
| `run_fixed_taskset_experiment.py`（E） | 固定排样读取、教师／基线、规模对照及 stdout 汇总 | `hga.py`、`wag_vns.py`、reference 的 fixed_taskset、model、scope、solution |
| `run_hga_tcp_candidate_cap_2_validation_100.py`（K） | 历史 K2 对照，同时是 P/C 必需的公共参数与数据工具，保留原位 | E；`hga.py`、`wag_vns.py`、`fixed_taskset.py`、`model.py`、`scope.py` |
| `benchmark_tcp_scheduler.py` | `--phase benchmark` 原生内核性能测量，输出 stdout | `hga.py`、`wag_vns.py`、`gnn_vns_br.py`、reference 的 scheduler、tcp_scheduler、fixed_taskset、model、scope |
| `run_exact_milp.py` | Gurobi 精确对照，`--dry-run` 只检查已有任务；正式结果存 exact_milp | `gurobi_milp.py`、`fixed_taskset.py`、`model.py` |

### 初始化研究分支（scripts/）

这些文件保留各自实验语义，不表示默认主模型都要加载；部分分支已结束，结果与失败证据继续保留。

| 文件 | 做什么 | 调用哪些本地文件 |
|---|---|---|
| `run_k5_entropy_tcp_selftrain.py` | 熵自适应候选和 TCP 自训练 | P、C、R；`gnn_vns_br.py`、`traditional_vns.py` |
| `run_k5_hg_tsd_rank_gnn.py` | Hilbert 路线重解码、重标注、排序训练 | P、C、R、W；`gnn_vns_br.py`、`traditional_vns.py` |
| `run_k5_hga_joint_init.py` | GNN 概率引导的动态 HGA 联合插入初始化 | P、C、R；`model.py`、`gnn_vns_br.py`、`traditional_vns.py` |
| `run_k5_tcp_aware_gnn_init.py` | 预测有向路线的 GNN-TCP-Route | P、C、R；`hga.py`、`wag_vns.py`、`gnn_vns_br.py`、`traditional_vns.py` |
| `run_k5_hga_route_joint_gnn.py` | 联合学习分配、路线、方向、Cmax 排序的 A/B 实验 | P、C、R；`hga.py`、`wag_vns.py`、`gnn_vns_br.py`、`traditional_vns.py` |
| `run_k5_hga_per_robot_decoder.py` | 固定分配下逐机器人路线解码 | P、C、R；`hga.py`、`wag_vns.py`、`gnn_vns_br.py`、`per_robot_route_decoder.py`、`traditional_vns.py` |
| `run_k5_cmaxrank_conditioned_route_gnn.py` | 固定 Cmax-Rank 归属的路线教师与条件解码 | P、C、R；`cmaxrank_fixed_route.py`、`per_robot_route_decoder.py`、`gnn_vns_br.py`、`traditional_vns.py`、`hga.py`、`wag_vns.py` |
| `run_k5_decoder_isolation_50.py` | 50 组交叉解码、归属／排序因素分离和后续消融 | P、R；`gnn_vns_br.py`、`traditional_vns.py`、`hga.py` |
| `run_k5_shared_state_route.py` | 固定三层归属、四机共享状态路线与 TCP 反馈 | P、C、R；`per_robot_route_decoder.py`、`gnn_vns_br.py`、`traditional_vns.py`、`hga.py`、`wag_vns.py` |

### 历史入口（scripts/archive/）

| 文件 | 历史实验 | 调用哪些本地文件 |
|---|---|---|
| `run_hga_tcp_candidate_cap_2_spacing_0p3_500.py` | 0.3m、500 组 HGA 原设置／K2 对照 | K |
| `run_hga_k2_spacing_0p5_250.py` | 0.5m、250 组 HGA／K2／TCP-GI 对照 | 上一归档脚本（再调用 K）；`hga.py` |
| `run_hga_tcp_gi_k2_100.py` | 20 组初始化规则检查及 100 组 TCP-GI 配对 | K；`hga.py` |
| `run_spacing_deadlock_experiment.py` | 间距、死锁恢复、派工重排与仲裁诊断 | E；`hga.py`、`wag_vns.py`、reference 的 fixed_taskset、geometry、model、scope、solution、tcp_scheduler |
| `run_itlfoa_inner_50.py` | 保存的 50 组 WAG 排样上运行 ITLFOA 内层 | E；`itlfoa_inner.py`、`model.py` |

仍从 DRL 执行，例如：

```powershell
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -X utf8 scripts/archive/run_spacing_deadlock_experiment.py --help
```

历史 CSV／报告里出现的旧命令保留为当时记录；重新调用以上 5 个入口时使用 `scripts/archive/`。DRL 之外的 `DRL_HPC_TRAIN_PACKAGE/` 是独立副本，本次未改动。

## 数据、权重、结果分别给谁使用

<details>
<summary>展开：数据与几何工具</summary>

| 文件／同类文件组 | 做什么 | 被谁读取 |
|---|---|---|
| `data/weld_layout/{train,validation,test}.jsonl` | 原始固定排样 | E、MILP、归一化工具 |
| `data/weld_layout/scale1000/{train,validation,test}.jsonl` | 0.3m 规模数据 | E、K、历史基线 |
| `data/weld_layout/scale1000_0p5m/{train,validation,test}.jsonl` | 当前 0.5m 训练／验证／测试排样 | P 及全部 GNN 分支 |
| `data/manifests/platform_dataset_manifest_v1.json` | Excel 数据目录与元数据 | `platform_instances.py` 及历史数据工具 |
| `data/manifests/dataset_split_v1.json`、`dataset_roles_v2.json`、`ranker_split_v2.json` | 既有数据划分和角色 | `dataset_split.py` 及对应测试 |
| `data/manifests/validation_set_v1.json`、`validation_set_v2.json` | 历史验证选择 | 数据适配／历史记录 |
| `data/manifests/development_{consumed,diagnostic,runtime,x_split}_set_v1.json` | 历史开发样本选择 | 数据适配工具、划分测试 |
| `data/development/f4_deadlock_stress_corpus.json`、`f4_method_independent_calibration_v1.json`、`s1_screening_diagnostic.sqlite` | 历史开发／压力诊断资料 | 对应历史分析；不作为当前 GNN 必需输入 |
| `data/independent/{final_coordination,upgraded_grc}/seed_*.xlsx` | 35 份独立历史 Excel 实例 | Excel 数据工具 |
| `data/local/platform_samples/data/{DEV_ONLY,ID_TEST,VALIDATION}/*.xlsx` | 3 份本地数据适配样例 | 数据划分测试 |
| `weld_data/C_layout_geometry.xlsx` | 单个结构／焊缝几何工作簿 | 下述三个图形工具 |
| `weld_data/plot_platform_layout.py` | 读取 Excel 并绘制平台布局 | pandas／matplotlib 等；不直接导入本地模块 |
| `weld_data/reconstruct_layout_geometry.py` | 从 Excel 重建底板、立板、三维焊缝并绘图 | 外部表格／绘图库；无直接本地模块导入 |
| `weld_data/reconstruct_assembly_structure.py` | 从结构 Excel 重建三维装配并绘图 | 外部表格／绘图库；无直接本地模块导入 |

</details>

<details>
<summary>展开：35 个模型权重与 1 个推理缓存</summary>

`models/tcp_event_v1/` 下的目录名与对应实验同名；以下列出实际存在的权重，不为缺失的路径补造文件。

| 文件／文件组 | 用途 | 加载者 |
|---|---|---|
| `models/selected_cmax_rank.pt` | 当前三层主权重 | 三层加载入口（显式路径）、共享状态路线入口 |
| `models/tcp_event_v1/gnn_init_vns_{k5,k5_cmaxrank,k5_entropy_tcp_selftrain,k5_hg_tsd,wag}/assignment_gat2.pt` | 5 个两层分配模型 | P、R、自训练、HG-TSD、WAG 入口 |
| `models/tcp_event_v1/gnn_init_vns_k5_tcpaware/route_gat.pt` | TCP-aware 有向路线模型 | TCP-aware 入口 |
| `models/tcp_event_v1/gnn_init_vns_k5_cmaxrank_conditioned_route/route_decoder.pt` | 条件路线解码权重 | 条件路线入口 |
| `models/tcp_event_v1/gnn_init_vns_k5_hga_route_joint/{A,B}/route_joint.pt` | 联合学习 A/B 权重，共 2 个 | 联合路线入口 |
| `models/tcp_event_v1/gnn_init_vns_k5_shared_state_route/route_decoder.pt` | 早期共享状态权重 | 历史研究保留 |
| `models/tcp_event_v1/gnn_init_vns_k5_shared_state_route_gat3/route_decoder.pt` | 三层分配下共享状态权重 | 共享状态路线入口 |
| `results/tcp_event_v1/gnn_training_depth/models/*.pt` | 15 个不同深度／目标／种子的权重，加 2 个 selected 权重，共 17 个 | 层数比较和默认三层加载函数 |
| `results/tcp_event_v1/gnn_training_depth/depth_confirmation/models/*.pt` | 4 个三／四层确认权重，加 2 个 selected 权重，共 6 个 | 确认验证、历史比较 |
| `experiments/gnn_init_vns_k5_shared_state_route_gat3/selection_baseline.pt` | 已计算的留出基线缓存，不是网络权重 | 共享状态路线入口 |

注意已有报告写过 `models/selected_assignment.pt`，但该根目录文件当前不存在；Assignment 对照权重实际保存在上述两个层数实验 models 目录。`gnn_init_vns_k5_hga_per_robot_decoder/route_decoder.pt` 也只在脚本中声明，本地没有该权重。清单列明现状，未重新训练或复制补齐。

</details>

<details>
<summary>展开：教师、实验结果、历史报告</summary>

结果文件不调用代码；它们由入口写出，再由训练／比较入口读取。CSV 不因路径名称相似而合并，评价政策、划分、候选与预算可能不同。

| 目录／文件组 | 内容 | 写出／读取入口 |
|---|---|---|
| `results/tcp_event_v1/hga_revised_k5_0p5m_teachers/teachers*.csv` | HGA-K5 教师，4 个小于 100MB 的分片 | P 写；P、R、层数与路线分支读 |
| `results/tcp_event_v1/wag_0p5m_s3a_teachers/teachers.csv` | WAG 教师 | W 写；WAG-GNN 训练读 |
| `results/tcp_event_v1/gnn_training_depth/` | 训练／验证 CSV、诊断 JSON、教师检查、比较表、报告和图；确认实验在 depth_confirmation 子目录 | `run_gnn_training_depth.py` |
| `experiments/gnn_init_vns/`、`gnn_init_vns_k5/` | 原有 GNN 与 K5-GNN 训练／VNS 验证 | P |
| `experiments/gnn_init_vns_k5_cmaxrank/` | 旧两层排序训练及验证 | R |
| `experiments/gnn_init_vns_k5_entropy_tcp_selftrain/` | 自训练标签、训练、验证 | 自训练入口 |
| `experiments/gnn_init_vns_k5_hg_tsd/` | Hilbert 重解码标签、训练、验证 | HG-TSD 入口 |
| `experiments/gnn_init_vns_k5_hga_joint/` | 动态联合插入初始化与报告 | 联合初始化入口 |
| `experiments/gnn_init_vns_k5_tcpaware/` | TCP-aware 路线训练／初始化 | TCP-aware 入口 |
| `experiments/gnn_init_vns_k5_hga_route_joint/{A,B}/` | 联合学习 A/B 训练与初始化；公共教师在其父目录 | 联合路线入口 |
| `experiments/gnn_init_vns_k5_hga_per_robot_decoder/` | 逐机器人路线教师／初始化和报告 | 逐机器人解码入口 |
| `experiments/gnn_init_vns_k5_cmaxrank_conditioned_route/` | 固定归属路线教师、训练及初始化；teachers/ 也给共享状态分支使用 | 条件路线入口、共享状态入口 |
| `experiments/gnn_init_vns_k5_decoder_isolation_50/`、`gnn_init_vns_k5_next_ablation/` | 交叉解码与后续消融 | 50 组隔离入口 |
| `experiments/gnn_init_vns_k5_shared_state_route/`、`gnn_init_vns_k5_shared_state_route_gat3/` | 早期报告与三层共享状态训练／初始化／缓存 | 共享状态入口 |
| `experiments/gnn_init_vns_wag/`、`test_gnn_init_vns_wag/`、`wag_vns_s3a_validation/` | WAG 教师 GNN 的训练历史、TEST 与 WAG 对照 | W |
| `experiments/hga_revised_k5_validation/`、`test_baselines/` | HGA 的 VALIDATION／TEST 对照与初始化诊断 | C、HGA TEST、各配对比较入口 |
| `results/tcp_event_v1/scale1000_baselines/`、`fixed_euclidean_split/`、`global_init_validation/` | 配对基线和全局初始化对照 | E；ITLFOA 等读既有排样 |
| `results/tcp_event_v1/hga_tcp_candidate_cap_2_validation_100/` | 历史 K2 对照 | K |
| `results/tcp_event_v1/{hga_k2_spacing_0p5_250,hga_tcp_candidate_cap_2_spacing_0p3_500,hga_tcp_gi_k2_100}/` | 归档 HGA 入口的选择、结果和报告 | 对应 archive 入口 |
| `results/tcp_event_v1/dispatch_reorder_0p5m/` | 重排／仲裁案例、时间线与汇总 | 归档间距／死锁入口 |
| `results/tcp_event_v1/` 顶层间距、IAFGI、死锁、ITLFOA CSV/JSONL/MD | 相同主题的历史分阶段证据 | 归档间距、ITLFOA 入口；K/P 也读部分排样 |
| `results/tcp_event_v1/exact_milp/` | MILP 状态 CSV 和 JSON | MILP 入口 |
| `results/fixed_euclidean_split/` | 旧任务快照与基线；tasksets.json 仍会被读取 | E |
| `results/native_priority/fixed_euclidean_split/` | 旧评价政策结果 | E 的历史政策选项 |
| `results/weld_layout/preview.png` | 既有排样预览图 | 人工查看 |
| `results/diagnostics/cleanup_bcb1608/` | 先前清理的 before/current 日志、XML、异常与诊断 | 人工追查，不是模型输入 |
| `results/diagnostics/cleanup_bcb1608/pytest_capture.py` | 历史 pytest 诊断插件，采集用例、耗时和异常，不改变测试判定 | pytest 显式加载时运行；依赖 pytest 和标准库 |
| `docs/UNIFIED_NATIVE_CMAX_REPORT.md` | TCP 约束、原生评价升级与旧版本差异 | 人工阅读；E 保留报告位置常量 |
| `docs/TCP_EVENT_V1_SCALE1000_BASELINES.md` | 1000 组配对基线报告 | 人工阅读；E 保留报告位置常量 |
| `docs/archive/FIXED_EUCLIDEAN_SPLIT_EXPERIMENT.md` | 固定任务旧实验及历史评价口径 | 人工追查；已归档 |
| `docs/archive/WAG_HGA_BASELINE_REPORT_20261111.md` | WAG/HGA 文献适配历史详报 | 人工追查；保留原归档位置 |
| `references/1-s2.0-S0957417425009212-main.pdf` | HGA 论文 | 人工核对 |
| `references/Novel method for welding gantry robot scheduling at shipyards.pdf` | WAG 论文 | 人工核对 |

`gnn_training_depth/report.md` 和各分支 `summary.md` 是已有实验结论的首选阅读入口；大 CSV 用于逐例复核。不要把历史 B32、native_priority 和当前 tcp_event_v1 的 Cmax 混成同一口径。2026-12-01 的 MILP 记录停在 Gurobi 规模受限许可证检查，未产生可行解／Cmax／BestBound。

</details>

## 14 个测试文件清单

| 文件（tests/） | 验证什么 | 主要覆盖文件 |
|---|---|---|
| `test_gnn_initialization.py` | GNN 分配初始化、合并、修复和 VNS 行为 | `traditional_vns.py`、`gnn_vns_br.py`、`fixed_taskset.py` |
| `test_shared_state_route_decoder.py` | 共享状态、联合指针解码及三层入口 | `per_robot_route_decoder.py`、`run_k5_shared_state_route.py` |
| `test_search_direction.py` | 方向优化与初始可行性 | `direction.py`、geometry、model、scheduler、exact |
| `test_hga_baseline.py` | HGA 算子、教师、K2/GI 历史入口和统计 | `hga.py`、`wag_vns.py`、K、归档 HGA 入口、reference 工具 |
| `test_wag_baseline.py` | WAG 分层分配、方向、初始化和原生路径 | `wag_vns.py`、common、reference 工具、归档间距入口 |
| `test_baseline_common.py` | 公共评价、训练流水线、分片、ITLFOA、历史统计 | common、hga、wag、itlfoa、P/E/K、归档间距／ITLFOA 入口 |
| `test_model_geometry.py` | 类型、配置、资格、切分、合并、图和来源 | model、geometry、fixed_taskset、scope、provenance、gnn_vns_br、基线 |
| `test_canonical_candidate.py` | 解规范化及候选动作正确性 | solution、candidate、certifier、geometry、fixed_taskset、scheduler |
| `test_interference_scheduler.py` | 连续干涉、等待与调度语义 | geometry、scheduler、certifier、model、solution |
| `test_scheduler_equivalence.py` | Python／原生／快速路径一致性 | scheduler、tcp_scheduler、dispatch_recovery、hga、wag、gnn_vns_br、E |
| `test_certifier_oracle.py` | 独立认证及微型 oracle | certifier、oracle、scheduler、model、solution |
| `test_exact.py` | 微型精确求解、下界、精确调度 | `mrta_exact/`、reference 的 certifier、oracle、scheduler、model、solution |
| `test_gurobi_milp.py` | 联合 MILP 和连续 TCP 分离 | gurobi_milp、fixed_taskset、tcp_scheduler、model、solution |
| `test_phase3_dataset_split.py` | Excel 输入及数据角色／划分 | platform_instances、dataset_split |

## 可以合并什么，为什么没有直接拼成大文件

| 对象 | 整理判断 |
|---|---|
| 多份导航／交接说明 | 用现有 README 统一导航；旧实验长表留在历史报告，避免新建又一份清单 |
| 脚本重复的 CSV、数据读取、checkpoint／训练循环、配对统计 | 适合逐步归入公共工具。当前 P、E、C、R、W 已被其他脚本当作模块导入；先列出依赖，后续可将公共函数迁入既有 src 模块，并让入口只保留参数与阶段分派 |
| 熵自训练、HG-TSD、TCP-aware、联合／共享路线解码 | 目标、教师、候选和输出字段不同；合成一个大入口会隐藏实验差异，本次保留独立文件 |
| `hga.py`、`wag_vns.py` 与主算法 | 主算法仍复用其数值工作区、合并、模板、插入与修复；不能按“基线”名称移走或删除 |
| `scheduler.py`、`tcp_scheduler.py`、oracle、certifier | 职责不同，Python 对照和独立认证仍有作用；保留现有检查 |
| 教师 CSV 分片、模型、不同评价政策结果 | 不合并大文件；保留当前分片和来源，避免超过 100MB 或混淆实验口径 |

当前源码尚未做函数搬迁或算法合并。本次先完成可验证的文件归档、主线纠正和完整导航，算法、邻域、训练目标及历史结果内容保持原样。后续如确需新增公共文件，先说明必要性并询问用户。
