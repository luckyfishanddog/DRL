# 统一S2-first + S3a-fallback：端到端Pilot

共享入口保持S2-first、S3a兜底，S2采用first且最多128节点；初始TCP冲突/数值异常不走普通死锁恢复。已完成COMBINED/T1/GAT2使用100ms软时间预算，其HGA长跑因小时级成本已停止。当前按单例200000有效子代、30分钟以内目标标定更严格预算；下列短跑使用各自注明的参数。
未改变SD=3.5m、DD=3.0m、epsilon、方向基因、固定切分/资格/原子合并。原始候选路线及固定方向与实际解码执行顺序分别保存。最终复用已算时间线，不做独立认证或重复终评。

|阶段|完成/50|FEASIBLE|其他状态|运行秒中位/最大|
|---|---:|---:|---|---:|
|COMBINED|50/50|44|{'DEADLOCK': 6}|0.002121/0.103698|
|T1|50/50|45|{'NO_SAVED_ROUTE': 5}|0.007417/0.014687|
|T2|0/50|0|{}|0.000000/0.000000|
|GAT2|50/50|50|{}|12.972953/98.877185|
|COMBINED_S3A_5MS|50/50|40|{'DEADLOCK': 10}|0.001225/0.008037|
|T1_S3A_5MS|50/50|45|{'NO_SAVED_ROUTE': 5}|0.007898/0.018981|
|T2_S3A_5MS|3/50|0|{'INTERRUPTED': 3}|1490.748000/1496.952000|

组合调度：实际保留原19可行19/19；S3a兜底调用7次，实际成功1次。时间均值/中位/P95/最大：0.012306/0.002121/0.088298/0.103698秒。

用户要求总墙钟超过30分钟全部停止；本轮在1815.48秒（30.258分钟）终止全部父子进程，没有后台实验继续运行。中断记录中的子代数和搜索时间是最后日志下界，未取得最终路线/时间线，不作为完整教师或算法判优依据。

T2_S3A_5MS：200000有效子代实测速，单例目标≤1800秒；未完成预算的记录不计入有效教师。

|排样|状态|已记录子代|已记录搜索分钟|旧Cmax|旧路线新调度Cmax|新HGA Cmax|
|---|---|---:|---:|---:|---:|---:|
|hga_iafgi_0p5_0030|INTERRUPTED|≥48319|≥24.949|||未完成|
|hga_iafgi_0p5_0177|INTERRUPTED|≥155572|≥24.846|6581.712090392692|6581.712090392692|未完成|
|scale_train_1446|INTERRUPTED|≥57151|≥24.550|9095.123903753269|9095.123903753269|未完成|
已记录3例，其中0例同时完成200000有效子代并在30分钟以内。INCOMPLETE的Cmax仅为中途已找到方案，不用于完整预算判优；调度失败或搜索限额耗尽均不证明物理无解。

原5个死锁教师：以下T2列指已停止的100ms批跑，新策略见上方实测速表。

|排样|原子任务数|T1|T2|T2 Cmax|T2秒|
|---|---:|---|---|---:|---:|
|hga_iafgi_0p5_0030|158|NO_SAVED_ROUTE|未完成/已停止|||
|hga_iafgi_0p5_0480|154|NO_SAVED_ROUTE|未完成/已停止|||
|scale_train_1402|123|NO_SAVED_ROUTE|未完成/已停止|||
|scale_train_2139|147|NO_SAVED_ROUTE|未完成/已停止|||
|scale_train_2616|148|NO_SAVED_ROUTE|未完成/已停止|||

GAT-2与旧版本共同可行50例，Cmax胜/平/负=34/2/14；平均/中位配对Cmax变化=-7.5337%/-5.9115%。
共同可行Cmax旧/新均值=9085.219/8373.606秒；旧/新运行秒均值=4.528/17.436。
本次VNS接受次数合计=1011；调度评价次数旧/新合计=23673/15828。旧CSV未保存VNS接受次数，不能补造旧值或计算其变化。
旧checkpoint只用于诊断，不是新调度目标下训练完成的模型。直接恢复checkpoint的BRConfig配置；本阶段未修改网络、特征、M1–M6或BRConfig默认值。旧/新运行时间来自不同机器及并发条件，不解释为纯调度器速度比。

性能短跑（每例2000有效子代，不计入完整T2）：

|策略/预算|排样|可行状态|实测秒|调度次数|S2累计秒|S3a累计秒|线性外推200000次/分钟|
|---|---|---|---:|---:|---:|---:|---:|
|PROFILE_S2_10MS|hga_iafgi_0p5_0030|NO_FEASIBLE_IN_SHORT_PROBE|128.796|5919|—|—|214.66|
|PROFILE_S2_10MS|hga_iafgi_0p5_0177|FEASIBLE|57.460|5835|—|—|95.77|
|PROFILE_S2_5MS|hga_iafgi_0p5_0030|NO_FEASIBLE_IN_SHORT_PROBE|125.091|5916|—|—|208.49|
|PROFILE_S2_5MS|hga_iafgi_0p5_0177|FEASIBLE|81.816|5712|—|—|136.36|
|PROFILE_S2_2MS|hga_iafgi_0p5_0030|FEASIBLE|109.259|5790|—|—|182.10|
|PROFILE_S2_2MS|hga_iafgi_0p5_0177|NO_FEASIBLE_IN_SHORT_PROBE|50.784|5823|—|—|84.64|
|PROFILE_S2_1MS|hga_iafgi_0p5_0030|FEASIBLE|115.906|5790|—|—|193.18|
|PROFILE_S2_1MS|hga_iafgi_0p5_0177|NO_FEASIBLE_IN_SHORT_PROBE|48.853|5859|—|—|81.42|
|PROFILE_COST_S2_5MS|hga_iafgi_0p5_0030|NO_FEASIBLE_IN_SHORT_PROBE|155.022|5916|67.633|78.608|258.37|
|PROFILE_COST_S2_5MS|hga_iafgi_0p5_0177|FEASIBLE|37.909|5721|19.021|13.833|63.18|
|PROFILE_COST_S2_1MS|hga_iafgi_0p5_0030|FEASIBLE|146.470|5790|68.089|71.034|244.12|
|PROFILE_COST_S2_1MS|hga_iafgi_0p5_0177|NO_FEASIBLE_IN_SHORT_PROBE|63.995|5859|27.687|30.421|106.66|
|PROFILE_OPTIMIZED_S2_5MS|hga_iafgi_0p5_0030|NO_FEASIBLE_IN_SHORT_PROBE|128.373|5916|55.843|65.619|213.95|
|PROFILE_OPTIMIZED_S2_5MS|hga_iafgi_0p5_0177|FEASIBLE|51.115|5871|25.391|21.472|85.19|
|PROFILE_OPTIMIZED_S2_1MS|hga_iafgi_0p5_0030|FEASIBLE|121.510|5790|59.143|56.086|202.52|
|PROFILE_OPTIMIZED_S2_1MS|hga_iafgi_0p5_0177|FEASIBLE|70.303|5760|30.187|33.648|117.17|
|PROFILE_REUSE_S2_5MS|hga_iafgi_0p5_0030|NO_FEASIBLE_IN_SHORT_PROBE|119.751|5916|52.171|61.176|199.59|
|PROFILE_REUSE_S2_5MS|hga_iafgi_0p5_0177|FEASIBLE|32.361|5613|17.148|11.467|53.94|
|PROFILE_REUSE_S2_1MS|hga_iafgi_0p5_0030|FEASIBLE|94.596|5790|44.694|44.982|157.66|
|PROFILE_REUSE_S2_1MS|hga_iafgi_0p5_0177|NO_FEASIBLE_IN_SHORT_PROBE|47.252|5847|20.601|22.447|78.75|
|PROFILE_S3A_PRIMARY_S2_5MS|hga_iafgi_0p5_0030|NO_FEASIBLE_IN_SHORT_PROBE|126.528|5907|56.521|64.670|210.88|
|PROFILE_S3A_PRIMARY_S2_5MS|hga_iafgi_0p5_0177|FEASIBLE|38.552|5709|19.457|14.977|64.25|
|PROFILE_S3A_PRIMARY_S2_1MS|hga_iafgi_0p5_0030|NO_FEASIBLE_IN_SHORT_PROBE|117.134|5898|52.123|59.765|195.22|
|PROFILE_S3A_PRIMARY_S2_1MS|hga_iafgi_0p5_0177|NO_FEASIBLE_IN_SHORT_PROBE|48.206|5874|21.068|22.709|80.34|
短跑外推含初始化开销，后续种群分布与缓存命中会变化；不能替代200000有效子代的实测。100ms慢批跑已因小时级开销终止，没有完整T2结果。当前先标定S2-first的严格预算，S3a-first仅作备选。

S2严格限时、S3a兜底：固定输入预算测量

|S2时间预算|完成|可行|保留原19例|耗时均值/P95/最大ms|相对100ms共同可行Cmax平均变化|
|---|---:|---:|---:|---:|---:|
|DISPATCH_S2_10MS|50|40|19|5.090/14.279/18.235|+0.047%|
|DISPATCH_S2_1MS|50|40|19|2.121/4.078/9.527|+1.860%|
|DISPATCH_S2_2MS|50|40|19|2.712/6.709/12.341|+1.860%|
|DISPATCH_S2_5MS|50|40|19|3.878/9.658/10.736|+1.120%|

T2尚无完成200000有效子代的案例，暂不能按完整案例外推3000例成本。完整50例完成前不作全量教师重跑判断。
TRAIN取全部5个原死锁及2995份完整可行路线的5个任务数量分层、每层9份；VALIDATION按任务数量分为10层、每层5份。相同排样、固定切分及原随机种子均复用，没有重新生成几何。
T1对5个旧DEADLOCK教师若无完整保存路线，记NO_SAVED_ROUTE、不伪造路线或Cmax；T2独立检验这5例能否由新搜索恢复。
results.csv保存必要路线、方向、主评价器已返回时间线及诊断；没有另建清单、哈希或模型文件。
