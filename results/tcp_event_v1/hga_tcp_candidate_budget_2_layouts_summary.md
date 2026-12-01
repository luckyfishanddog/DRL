# HGA 候选 TCP 预算：两个排样

2026-12-01完成。按用户补充要求，不补跑无上限HGA；只顺序实跑两个K=2排样，各完成200000次有效子代，以ITERATION_LIMIT结束。未触发25分钟上限，不运行K=1。

|间距|方案|运行时间(s)|候选TCP次数|搜索TCP死锁比例|最终可行性|
|---|---|---:|---:|---:|---|
|0.3m|无上限（历史旧路径）|1911.164|0|24.037%|无可行解，终局原因未记录|
|0.3m|K=2（本次）|376.544|382826|51.304%|派工死锁|
|0.5m|无上限（历史旧路径）|971.351|未记录|44.716%|派工死锁|
|0.5m|K=2（本次）|320.525|345562|39.117%|可行，Cmax=6606.036s|

搜索死锁比例=search.dispatch_deadlock/search.native_evaluations。最终死锁仅按完整预算后无可行解且terminal_failure.reason=dispatch_deadlock判断。全部18项指标保存在同名CSV，共4行，历史缺失字段留空。

两个样本均150个原子任务，排除此前十组间距对照的全部layout_id，直接读取原数据：
- 0.3m：scale_train_0930，geometry_seed=2026112714；来源data/weld_layout/scale1000/train.jsonl。历史完整预算无解、200000次搜索评价全部失败；缺terminal_failure，无法严格确认终局死锁，按同规模且失败严重的后备规则选择，不把first_failure当作终局原因。
- 0.5m：hga_iafgi_0p5_0361，geometry_seed=202611290361；来源results/tcp_event_v1/hga_iafgi_spacing_0p5_500_layouts.jsonl。历史完整预算终局明确为dispatch_deadlock。

历史来源分别为results/tcp_event_v1/scale1000_baselines/hga.csv和results/tcp_event_v1/hga_original_spacing_0p5_500.csv。参数缺vnd_tcp_candidate_cap时按None匹配。历史科学配置、算法参数及seed匹配，但采用每个完整子代一次TCP、无当前VND内部候选反馈的旧路径，资源竞争环境也不可核验，不能作为当前HEAD无上限反馈的严格计时对照。0.3m候选次数0取自原accounting；0.5m未保存该字段，不补猜。0.3m历史final_deadlock及terminal_failure_reason留空；0.5m历史search_runtime_s由总时间减初始化时间计算。

K=2相对上述历史分别少1534.620秒（80.298%）和650.827秒（67.002%），仅作观察。当前总reference_calls为574239/518343，历史均200040，不能宣称比历史完整TCP调用更少。代码及实际计数确认每个VND至多2次候选TCP、至多1次基准，初始化可复用基准，结束后复用最后接受的native arrays。

结论：两例实际耗时6.28/5.34分钟；相对历史，0.5m由死锁变可行，0.3m仍无解，不能宣布整体死锁问题已解决。K=2值得作为显式时间预算选项保留；没有实跑当前无上限，尚不支持宣称最终质量无损或全面替代默认。默认None保留兼容；未触发降级条件，没有依据改用K=1。

修改4个既有文件：src/mrta_baselines/hga.py、scripts/run_hga_iafgi_spacing_500.py、scripts/run_hga_neighbor_constraint_validation_100.py、tests/test_hga_baseline.py。新增vnd_tcp_candidate_cap: int | None = None；独立计数跨所有pass和M1–M6，仅在通过原资格、路线代价与下界筛选后真正调用候选TCP时增加，第2次接受/拒绝决策后立即返回。ROUTE_CYCLE、first-improvement、alpha-nearness、资格、固定焊缝合并、POST/完成比例/结束时间死锁进展比较及种群机制均保留。

正式参数：seed=20261129；TCP_SCIENTIFIC_CONFIG_V1/TCP_SCOPE_V1；init_mode=original；mu=20、lambda_size=10、alpha=20、max_iterations=200000、initialization_reference_limit=20、pattern_mutation_probability=0.15、direction_encoding=EXPLICIT、vnd_objective=ROUTE_CYCLE；vnd_max_passes=None、vnd_candidate_cap=None、vnd_tcp_candidate_cap=2；time_limit=math.inf、checkpoints=()、certify=False、candidate_evaluator=priority_schedule、fixed_taskset=ts、initialization_only=False。

环境：D:\pybullet_test\.venv\Scripts\python.exe，在DRL目录执行；Windows 10.0.19045、Python 3.11.9、NumPy 2.4.6、Numba 0.68.1。NUMBA/OMP/MKL/OPENBLAS/NUMEXPR线程数全部为1，两例独立新进程顺序执行、均含冷JIT。初始化/搜索时间分别63.351/313.193秒、65.347/255.178秒。

仅运行tests/test_hga_baseline.py相关测试：40 passed、144 deselected，207.62秒。覆盖None行为、跨pass预算、第二次接受/拒绝的native state、资格及合并、基准和终局复用；未运行其他测试文件。使用-B、-p no:cacheprovider。

修改前六个重点文件与GitHub提交8487feff8fa274821c1fb0b473bfec16c925ee4a内容一致。common.py及tcp_scheduler.py逐字未改；两份排样及两份历史CSV大小、修改时间未变。仅新增事先获批的本CSV和本汇总，无新脚本、日志、教师数据文件，均远小于100MB。
