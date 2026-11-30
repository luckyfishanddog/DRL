# 0.5 m净距：500组HGA-original / 完整HGA-IAFGI配对实验

已保存正式排样500/500组，20 m × 12 m，原TRAIN型号库，矩形净距0.5 m。
直接调用原pack_platform(..., spacing=0.5)，保持1024次试排与最大矩形占用面积规则；新geometry_seed，排样和已有数据按原same_layout检查无几何重复。
两种方法均为完整HGA：mu=20、lambda_size=10、alpha=20、200000次有效子代，EXPLICIT、ROUTE_CYCLE、完整M1–M6 VND，无额外VND上限。
算法seed=20261129，TCP_SCIENTIFIC_CONFIG_V1 / TCP_SCOPE_V1，time_limit=inf、checkpoints=()、certify=False；init_mode分别为original和iafgi，initialization_only=False。
直接使用返回的schedule与tcp_diagnostics，不在结束后调度。所有比例仅以完成200000次的记录为分母；ERROR及未完成样本不计入失败。

|指标|HGA-original|HGA-IAFGI|
|---|---:|---:|
|目标样本数|500|500|
|完整运行样本数|500|500|
|待完成样本数|0|0|
|最终可行数|453|487|
|最终可行率|90.600%|97.400%|
|最终派工死锁数|47|13|
|最终派工死锁率|9.400%|2.600%|
|初始化可行数|0|342|
|其他失败原因|{}|{}|
|ERROR（不计失败）|0|0|
|未完成尝试（不计失败）|0|0|
|完整运行平均秒数|693.237|685.364|
|完整运行中位秒数|652.278|648.232|

最终派工死锁严格要求完整200000次、最终无可行解、现有tcp_diagnostics.terminal_failure.reason=dispatch_deadlock。terminal_failure沿用算法已有的最深执行失败见证，不用候选死锁计数推断终局。

## 候选级统计

|方法/阶段|native_evaluations|dispatch_deadlock|initial_tcp_conflict|feasible|numeric_failure|候选派工死锁率|
|---|---:|---:|---:|---:|---:|---:|
|HGA-original/initialization|20000|11738|8262|0|0|58.690%|
|HGA-original/search|100000000|34726027|42783676|22490297|0|34.726%|
|HGA-IAFGI/initialization|39033|34644|3601|788|0|88.756%|
|HGA-IAFGI/search|100000000|32340480|42745634|24913886|0|32.340%|

候选派工死锁率=dispatch_deadlock/native_evaluations，按原生评价次数汇总。初始化缓存及IAFGI自身构造可能使初始评价次数不同，搜索预算保持一致。最终可行样本中的失败候选仍计入候选统计，样本本身计为可行。

## 相同排样的配对变化

双组均完成的配对数：500/500；以下变化仅基于这500对。

|配对类别|数量|
|---|---:|
|两者均可行|449|
|original失败、IAFGI成功|38|
|original成功、IAFGI失败|4|
|两者均失败|9|

IAFGI相对original最终可行率变化：6.800个百分点；最终派工死锁率变化：-6.800个百分点。

## 实验结论

在这500组配对样本及固定种子下，IAFGI提高了最终可行率：90.600%→97.400%，变化+6.800个百分点；新增成功38组，转为失败4组。
最终派工死锁率为9.400%→2.600%，变化-6.800个百分点；该结论针对完整进化结果，不以初始化可行率替代。
HGA-original搜索中有34726027/100000000次派工死锁候选（34.726%）；样本级最终派工死锁为47/500。候选级与样本级结果分别报告。
HGA-IAFGI搜索中有32340480/100000000次派工死锁候选（32.340%）；样本级最终派工死锁为13/500。候选级与样本级结果分别报告。
以上为固定样本和种子的描述性结果；原生派工失败不等于物理无解。

结果文件：hga_iafgi_spacing_0p5_500.csv；排样文件：hga_iafgi_spacing_0p5_500_layouts.jsonl。
每条CSV对应一个排样/一种方法；中断前ERROR或未完成尝试保留供核查，恢复仅补尚无完整记录的组合。每文件小于100000000字节。
