# 双滑轨四机器人焊缝分配与排序

## 当前研究主线

当前继续发展的方法是：**GNN 初始化 + 传统 VNS-6 + 原生 TCP 调度评价**。

流程固定为：

1. 从原始父焊缝生成不可变原子任务集。
2. 用训练好的 AssignmentGAT 预测各原子任务的机器人分配概率。
3. 按机器人资格生成四条路线，并处理方向。
4. 强制合并同一机器人负责的连续原子任务，进行排序。
5. 对初始解执行必要的原生 TCP 可行性修复。
6. 使用传统 VNS-6 优化；需要对照时保留传统 VNS-4。
7. 使用原生 TCP 调度器返回状态、Cmax、四机完工时间和操作时间线。

GNN 只负责初始化分配，不承担瓶颈重构、候选动作排序或独立的搜索算法。传统 VNS 的邻域、轮次、评价预算和 TCP 约束以现有源码为准。

## 共享实现与模型

| 内容 | 位置 |
|---|---|
| AssignmentGAT、固定任务图、State、FixedWorkspace | `src/mrta_search/gnn_vns_br.py`（保留为共享模块名） |
| GNN 分配初始化、HG-TSD、传统 VNS-4/VNS-6、归一化与训练线程工具 | `src/mrta_search/traditional_vns.py` |
| 固定原子任务与连续合并 | `src/mrta_reference/fixed_taskset.py` |
| 几何、模型和科学配置 | `src/mrta_reference/geometry.py`、`src/mrta_reference/model.py` |
| 正式范围 | `src/mrta_reference/scope.py` |
| 原生 TCP 调度 | `src/mrta_reference/tcp_scheduler.py` |
| 通用方向优化 | `src/mrta_search/direction.py` |

图包含全部固定原子任务和四个机器人节点。节点、关系、边属性、特征归一化及 AssignmentGAT 参数结构必须与其检查点保持一致。现役检查点位于：

- `models/tcp_event_v1/gnn_init_vns_k5/`
- `models/tcp_event_v1/gnn_init_vns_k5_cmaxrank/`
- `models/tcp_event_v1/gnn_init_vns_k5_entropy_tcp_selftrain/`
- `models/tcp_event_v1/gnn_init_vns_k5_hg_tsd/`
- `models/tcp_event_v1/gnn_init_vns_k5_tcpaware/`
- `models/tcp_event_v1/gnn_init_vns_wag/`

## 固定任务域与 TCP 约束

`fixed_taskset.py` 是唯一切分来源。当前规则包括：

- 能由单侧机器人承担整条父焊缝时使用 WHOLE，不为优化而重新生成切分。
- 共享带内按当前 Y 规则处理；长焊缝按当前 X 与长段规则切分。
- 保留机器人硬资格，以及同轨和跨轨连续 TCP 干涉检查。
- 同父、同机器人、连续原子任务必须合并，再计算 SETUP/WELD/POST。
- 搜索过程中不增加、删除或移动原子边界。

正式 Cmax 使用现有原生 Numba TCP 内核，失败状态不会伪填有限 Cmax。最终方案复用已经计算的原生时间线，不在输出前重复调度。通用 Python reference 继续用于 oracle、精确工具与测试，不替代正式评价口径。

## GNN 训练与验证入口

统一使用 `D:\pybullet_test\.venv\Scripts\python.exe`，从本目录运行；下列命令仅列出现有入口，不要求重新训练或重跑正式实验。

### HGA-Revised-K5 教师、GAT-2 与 GNN+VNS-6

```powershell
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/run_hga_k2_0p5m_train.py --stage k5-summary
```

该脚本保留 `k5-teachers`、`k5-train`、`k5-validate`、`k5-all`、`k5-summary` 阶段。教师位于 `results/tcp_event_v1/hga_revised_k5_0p5m_teachers/`，模型和验证分别位于 `models/tcp_event_v1/gnn_init_vns_k5/`、`experiments/gnn_init_vns_k5/`。

### Cmax-Rank、熵自适应、HG-TSD、HGA 联合初始化与 TCP-aware 路线模型

```powershell
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/run_k5_cmax_rank_gnn.py --stage status
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/run_k5_entropy_tcp_selftrain.py --stage status
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/run_k5_hg_tsd_rank_gnn.py --stage status
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/run_k5_hga_joint_init.py --stage status
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/run_k5_tcp_aware_gnn_init.py --stage status
```

现有训练、标签收集、验证和汇总阶段仍由各脚本的 `--stage` 参数提供。其实验目录完整保留：

- `experiments/gnn_init_vns_k5_cmaxrank/`
- `experiments/gnn_init_vns_k5_entropy_tcp_selftrain/`
- `experiments/gnn_init_vns_k5_hg_tsd/`
- `experiments/gnn_init_vns_k5_hga_joint/`
- `experiments/gnn_init_vns_k5_tcpaware/`

### WAG 教师 AssignmentGAT 与配对验证

```powershell
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/run_wag_vns_s3a_validation.py --study summary
```

该入口保留 WAG+VNS、GNN+VNS（WAG）、GNN+VNS-4 和 GNN+VNS-6。教师位于 `results/tcp_event_v1/wag_0p5m_s3a_teachers/`，模型位于 `models/tcp_event_v1/gnn_init_vns_wag/`，结果位于 `experiments/gnn_init_vns_wag/` 与 `experiments/test_gnn_init_vns_wag/`。

## HGA/WAG 基线与调度器基准

基线实现保留在 `src/mrta_baselines/hga.py`、`wag_vns.py`、`common.py`，原有结果和教师 CSV 不作为缓存重新生成。固定任务基线入口示例：

```powershell
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/run_fixed_taskset_experiment.py summary
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/run_fixed_taskset_experiment.py scale1000-baselines --check-only
```

调度器性能基准仅保留 `benchmark` 阶段，输出到 stdout，不训练模型或改写历史结果：

```powershell
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B -u -X utf8 scripts/benchmark_tcp_scheduler.py --phase benchmark --count 3000
```

WAG/HGA 历史证据另见 `docs/archive/WAG_HGA_BASELINE_REPORT_20261111.md`；固定任务和调度器混合报告中的有效基线内容继续保留。

## Gurobi 连续时间 MILP 对照

精确求解代码保留在 `src/mrta_exact/`。可选依赖安装与现有入口：

```powershell
& 'D:\pybullet_test\.venv\Scripts\python.exe' -m pip install -e ".[exact]"
& 'D:\pybullet_test\.venv\Scripts\python.exe' -B scripts/run_exact_milp.py --time-limit 600 --threads 4 --mip-gap 0
```

模型在当前固定原子域内联合决定机器人分配、连续合并、路线、方向与连续时间 TCP 协调，通过约束生成加入 `tcp_forbidden()` 禁区析取。`--dry-run` 只从既有几何重建任务集，不生成排样。结果写入 `results/tcp_event_v1/exact_milp/`，不会用原生调度结果覆盖 MILP 时间线。

2026-12-01 的真实实例在 Gurobi 规模受限许可证检查处停止，未产生可行解、Cmax 或 BestBound；该限制不代表模型或实例不可行。

## 数据与实验产物

以下内容继续保留并作为现行输入或历史结果：

- `data/weld_layout/` 全部原始排样及当前 manifest。
- `data/weld_layout/scale1000/`、`data/weld_layout/scale1000_0p5m/`。
- 当前 GNN 训练标签、有效训练数据、HGA-Revised-K5 与 WAG 教师 CSV。
- 当前 HGA/WAG 基线、验证结果和 MILP 结果。
- `experiments/gnn_init_vns_k5*`、`experiments/gnn_init_vns_wag/` 及 `experiments/test_gnn_init_vns_wag/` 中与现行 GNN+VNS 有关的结果。

生成结果仍按现有 `models/`、`experiments/`、`results/` 分类保存，单文件必须小于 100MB。测试或状态检查不应重新训练、重生成教师、重生成排样或覆盖既有实验记录。
