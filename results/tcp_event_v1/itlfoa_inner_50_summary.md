# ITLFOA 内层50排样实测

原文：[Xiao & Lin (2026), Applied Sciences 16, 1085](https://doi.org/10.3390/app16021085)。核对用户提供PDF第16-20页、第4.2节、Algorithm 1及第5.1节；80代见第5.2节。

## 实现与必要适配

- 40个个体、80代、每个个体每代1个邻域；四算子等概率随机选择，无额外扰动概率。每代在父代与40个邻域中做轮盘赌，保留一份全局精英；sigma<0.3时替换8个非精英位置。
- 原文未给轮盘赌权重及sigma归一化公式。本实现按目标排序赋权w=N-首个同分排名（排名从0开始，同分同权），sigma=std((w-min(w))/(max(w)-min(w)))，全同分时为0。这是明确的实现约定，不宣称是作者未公布的公式。
- 可行解仅按Cmax排序。不可行解依次按剩余原子任务数、剩余焊缝长度、部分计划Cmax排序；这是项目TCP死锁适配，非论文原有机制，不给不可行解伪造可行Cmax。
- 基因覆盖固定原子任务，恰好一次、资格合法；解码前复用既有连续原子合并，再复用原方向生成与MOVE/SETUP/WELD/POST模板。方向没有新邻域或新搜索模块。
- 实际WAG50入口使用fixed_taskset.patterns，未走动态_initial_patterns。复用scale3000_tasksets和_blocks_for：基础train.jsonl只含本批train_15，其余49例来自既有scale1000/train.jsonl。全部原几何、固定切分及TCP参数保持相同，没有生成新数据文件。
- 物理配置沿用TCP_SCIENTIFIC_CONFIG_V1：20m×12m、SD=3.5m、DD=3.0m、Y共享带[5,7]；焊接/空走速度0.0108/0.20m/s，SETUP/POST为20/30秒。原论文的工作区及速度没有替换本项目参数，也未人为添加原文的机器人独立X工作区。
- 文献式SSGS仅在完成事件取每台空闲机器人的下一项任务；先筛当前已提交运动冲突，再按剩余焊缝长度剔除冲突候选（长度平局保留较小机器人编号）。不会永久删除被剔除任务，不使用earliest-start派工。
- 一个任务块中的MOVE/SETUP/WELD/POST连续执行。被剔除机器人在当前TCP处WAIT到下一个任务完成事件；连续检查WAIT与活动/候选运动。WAIT不安全时否决对应候选或返回死锁，不回溯、不改变姿态、不另选等待时刻。闭合完成端点后的事件时间取nextafter(T,+inf)，仅分离浮点闭合边界。
- 空路线不占位，最后POST之后释放TCP，沿用既有物理语义。死锁返回已经提交的部分计划；剩余任务数按尚未排入完整任务块的原子任务统计，完整提交的POST才算已安排完成。
- best_remaining_tasks记录所见最优不可行个体的剩余原子任务数，即使另有可行解也保留此诊断；若从未出现不可行个体则为空。
- 所有可行率/Cmax来自本模块的串行解码。没有调用tcp_dispatch_templates、其他调度器或独立认证。WAG为既有操作级派工结果，因此比较的是搜索与各自解码规则的组合，不能将差异单独归因为搜索算子。

## 运行与样本

解释器：`D:\pybullet_test\.venv\Scripts\python.exe`；在DRL目录执行：

```powershell
$env:MRTA_SCIENCE_VERSION = "tcp_event_v1"
& "D:\pybullet_test\.venv\Scripts\python.exe" -B -u -X utf8 scripts/run_itlfoa_inner_50.py --workers 3
```

样本顺序直接采用既有wag_vns_50.csv行顺序，第i条（i从0开始）使用20261129+i。每个进程Numba单线程。逐例保存，仅跳过已完整结束的记录；WAG/HGA没有重跑。参数固定，无参数搜索。每例初始与邻域提案共40+80×40=3240次，另有按既定多样性规则触发的替换解码。

已完成 50/50 例，每例80代；初始种群存在可行个体的排样 0/50；
初始个体可行数 0/2000；最终可行 0/50；
初始无可行而最终恢复 0 例；初始和最终均不可行 50 例。

初始布局可行率 0.0%；初始个体可行率 0.0%；最终布局可行率 0.0%。

本批没有可行解，不报告伪造的Cmax。
全样本中位运行时间：2.187572秒（首次编译计入对应排样）。

## 与既有WAG按layout_id对齐

两者均可行 0；仅ITLFOA可行 0；仅WAG可行 12；两者均未找到可行解 38。

同50例WAG已有可行 12/50（使用其原有种子20261129）；ITLFOA采用按序号递增种子，两者也不是等评价次数或相同派工策略的比较。

## 主要直接阻塞原因

- WAIT_CONFLICT_BEFORE_NEXT_COMPLETION：26例。已有活动MOVE/WELD等操作在下一个整任务完成事件之前会与空闲机器人的原地WAIT冲突，文献事件推进无法安全延续到该事件。
- WAIT_VETO_REMOVED_LAST_CANDIDATE：24例。候选经过剩余长度仲裁后，幸存任务又被其他机器人的原地WAIT占位否决；此时没有可推进的活动任务。
- 所选最优失败记录中，同轨机器人对48例，对轨机器人对2例。
- 最优失败仍余38–147项原子任务。

## 全部逐例结果

|序号|layout_id|seed|任务数|初始可行/40|最终可行|首次可行代|可行Cmax(s)|最优不可行剩余|运行(s)|WAG可行|
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|
|1|scale_train_0355|20261129|191|0|False|||147|18.386554|False|
|2|scale_train_0739|20261130|197|0|False|||143|18.640669|False|
|3|scale_train_1646|20261131|185|0|False|||131|18.061604|False|
|4|scale_train_0511|20261132|188|0|False|||119|2.435044|False|
|5|scale_train_2078|20261133|183|0|False|||105|2.451622|False|
|6|scale_train_2404|20261134|181|0|False|||123|2.546481|False|
|7|scale_train_1070|20261135|180|0|False|||138|2.460253|False|
|8|scale_train_1730|20261136|177|0|False|||106|2.422790|False|
|9|scale_train_2702|20261137|173|0|False|||110|2.195233|False|
|10|train_42|20261138|174|0|False|||122|2.169443|False|
|11|scale_train_0481|20261139|172|0|False|||105|2.300595|False|
|12|scale_train_2831|20261140|172|0|False|||117|2.318376|False|
|13|scale_train_1073|20261141|171|0|False|||114|2.116530|False|
|14|scale_train_1559|20261142|170|0|False|||111|2.561772|False|
|15|scale_train_2157|20261143|168|0|False|||95|2.557003|True|
|16|scale_train_1813|20261144|169|0|False|||119|2.476076|True|
|17|scale_train_0784|20261145|166|0|False|||99|2.407962|False|
|18|scale_train_2291|20261146|178|0|False|||122|2.395335|True|
|19|scale_train_1453|20261147|165|0|False|||100|2.077688|False|
|20|scale_train_2153|20261148|164|0|False|||100|1.870839|False|
|21|scale_train_1053|20261149|163|0|False|||96|1.994484|False|
|22|train_60|20261150|163|0|False|||105|2.168587|False|
|23|scale_train_1966|20261151|162|0|False|||118|1.820875|False|
|24|scale_train_2446|20261152|161|0|False|||85|1.865210|False|
|25|scale_train_0345|20261153|160|0|False|||109|2.131785|False|
|26|scale_train_2963|20261154|160|0|False|||93|2.179911|False|
|27|scale_train_1078|20261155|176|0|False|||129|2.326159|True|
|28|scale_train_2589|20261156|167|0|False|||106|2.294957|True|
|29|scale_train_0859|20261157|157|0|False|||81|2.177937|False|
|30|scale_train_1616|20261158|156|0|False|||105|2.284294|False|
|31|scale_train_2482|20261159|155|0|False|||101|2.129095|False|
|32|scale_train_0427|20261160|154|0|False|||110|2.073419|False|
|33|scale_train_2930|20261161|166|0|False|||98|2.241734|True|
|34|scale_train_0512|20261162|153|0|False|||95|2.261779|False|
|35|scale_train_0363|20261163|158|0|False|||115|2.308758|True|
|36|scale_train_0622|20261164|151|0|False|||88|2.514284|False|
|37|scale_train_0254|20261165|150|0|False|||107|2.312928|False|
|38|scale_train_2991|20261166|148|0|False|||84|2.232889|False|
|39|scale_train_2592|20261167|147|0|False|||97|2.104785|False|
|40|scale_train_2062|20261168|146|0|False|||86|1.958522|False|
|41|scale_train_0786|20261169|145|0|False|||92|2.117506|False|
|42|scale_train_1298|20261170|143|0|False|||106|2.001032|False|
|43|scale_train_0431|20261171|159|0|False|||108|1.761855|True|
|44|scale_train_2051|20261172|138|0|False|||91|1.754170|False|
|45|train_15|20261173|139|0|False|||81|1.746193|True|
|46|scale_train_2680|20261174|131|0|False|||75|1.631028|False|
|47|scale_train_0706|20261175|125|0|False|||38|1.763448|False|
|48|scale_train_0734|20261176|152|0|False|||99|1.737026|True|
|49|scale_train_2524|20261177|135|0|False|||83|1.769525|True|
|50|scale_train_2921|20261178|154|0|False|||110|1.899750|True|

## 未获可行解的直接原因

|layout_id|最优不可行剩余任务|直接原因|
|---|---:|---|
|scale_train_0355|147|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=2412.55941361; R3/R2; operation=MOVE|
|scale_train_0739|143|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=1679.3318587; R0/R1; operation=MOVE|
|scale_train_1646|131|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=1879.2959512; R1/R0; operation=WELD|
|scale_train_0511|119|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=3678.04115929; R2/R3; operation=MOVE|
|scale_train_2078|105|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=5502.00773428; R2/R3; operation=WAIT|
|scale_train_2404|123|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=2185.39247818; R1/R0; operation=MOVE|
|scale_train_1070|138|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=2253.98455597; R1/R0; operation=MOVE|
|scale_train_1730|106|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=3074.50116147; R1/R0; operation=MOVE|
|scale_train_2702|110|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=4669.52402952; R3/R2; operation=WAIT|
|train_42|122|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=2568.01016499; R3/R2; operation=WELD|
|scale_train_0481|105|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=2200.86362057; R0/R1; operation=WELD|
|scale_train_2831|117|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=1814.45704677; R3/R2; operation=WELD|
|scale_train_1073|114|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=2120.57864389; R0/R1; operation=MOVE|
|scale_train_1559|111|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=5199.90524855; R3/R2; operation=WAIT|
|scale_train_2157|95|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=4007.12877864; R0/R1; operation=MOVE|
|scale_train_1813|119|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=1313.50299457; R0/R1; operation=WELD|
|scale_train_0784|99|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=5054.98638986; R3/R2; operation=WAIT|
|scale_train_2291|122|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=3205.68317208; R3/R2; operation=WAIT|
|scale_train_1453|100|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=5769.9945131; R2/R3; operation=WAIT|
|scale_train_2153|100|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=5825.31194837; R3/R2; operation=WAIT|
|scale_train_1053|96|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=4038.89797111; R2/R3; operation=WAIT|
|train_60|105|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=4896.16468436; R2/R3; operation=WAIT|
|scale_train_1966|118|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=3291.6931432; R2/R3; operation=WAIT|
|scale_train_2446|85|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=5342.43527746; R2/R3; operation=WAIT|
|scale_train_0345|109|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=4535.4285218; R3/R2; operation=MOVE|
|scale_train_2963|93|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=3758.24238505; R3/R2; operation=MOVE|
|scale_train_1078|129|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=2675.17792129; R1/R0; operation=WELD|
|scale_train_2589|106|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=3747.98149695; R3/R2; operation=WELD|
|scale_train_0859|81|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=3487.16826185; R2/R3; operation=WAIT|
|scale_train_1616|105|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=2169.93568488; R0/R1; operation=MOVE|
|scale_train_2482|101|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=4523.38166842; R1/R2; operation=WAIT|
|scale_train_0427|110|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=1147.31882638; R3/R2; operation=WELD|
|scale_train_2930|98|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=4839.73304784; R3/R2; operation=WAIT|
|scale_train_0512|95|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=4006.15277; R2/R3; operation=WAIT|
|scale_train_0363|115|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=1148.16525251; R0/R1; operation=WELD|
|scale_train_0622|88|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=2781.39308166; R2/R3; operation=WAIT|
|scale_train_0254|107|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=3404.06974692; R0/R1; operation=MOVE|
|scale_train_2991|84|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=4503.59372924; R3/R2; operation=WAIT|
|scale_train_2592|97|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=1553.39167079; R3/R2; operation=WELD|
|scale_train_2062|86|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=1427.69433855; R1/R0; operation=WELD|
|scale_train_0786|92|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=4500.83801325; R2/R3; operation=WAIT|
|scale_train_1298|106|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=4112.42308169; R2/R3; operation=WAIT|
|scale_train_0431|108|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=4028.97395308; R2/R3; operation=WAIT|
|scale_train_2051|91|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=3759.64285008; R3/R2; operation=WAIT|
|train_15|81|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=3050.57805843; R0/R1; operation=WELD|
|scale_train_2680|75|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=3391.80267154; R0/R2; operation=WAIT|
|scale_train_0706|38|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=10062.3610297; R2/R3; operation=WAIT|
|scale_train_0734|99|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=1639.59919471; R3/R2; operation=MOVE|
|scale_train_2524|83|WAIT_CONFLICT_BEFORE_NEXT_COMPLETION; t=4047.29787216; R0/R1; operation=MOVE|
|scale_train_2921|110|WAIT_VETO_REMOVED_LAST_CANDIDATE; t=2564.24504612; R3/R2; operation=WAIT|

未找到可行解只说明这一次40个体、80代搜索与任务级SSGS的组合未找到解。初始TCP冲突可由分配/首任务顺序引起；WAIT阻塞直接反映当前候选、原地占位和仅在任务完成事件重试之间的约束交互。仅凭本轮结果不能定量分离搜索覆盖不足与解码规则限制，更不能断言数学无解。
下一步应优先检查已记录的WAIT阻塞和完成事件限制，研究任务级串行规则与TCP操作语义的适配。若需区分搜索与派工，应另行设计保持搜索不变的解码消融，并明确它改变了文献机制；本次不开展交叉重调度、认证或新实验。
