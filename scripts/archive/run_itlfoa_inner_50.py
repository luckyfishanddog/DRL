"""ITLFOA paper inner algorithm on exactly the saved WAG fifty layouts."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import io
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('MRTA_SCIENCE_VERSION', 'tcp_event_v1')

from mrta_baselines.itlfoa_inner import run_itlfoa_inner, POPULATION_SIZE, GENERATIONS
from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
from run_fixed_taskset_experiment import scale3000_tasksets


WAG = ROOT/'results/tcp_event_v1/global_init_validation/wag_vns_50.csv'
CSV = ROOT/'results/tcp_event_v1/itlfoa_inner_50.csv'
SUMMARY = ROOT/'results/tcp_event_v1/itlfoa_inner_50_summary.md'
BASE_SEED = 20261129
LIMIT = 100_000_000
FIELDS = ('layout_id','task_count','initial_feasible_count','initial_feasible_rate',
          'final_feasible','first_feasible_generation','best_cmax','best_remaining_tasks','runtime_s','failure_reason')


def load_cases():
    if os.environ['MRTA_SCIENCE_VERSION'] != 'tcp_event_v1':
        raise ValueError('set MRTA_SCIENCE_VERSION=tcp_event_v1')
    with WAG.open(encoding='utf-8', newline='') as stream:
        wag = list(csv.DictReader(stream))
    names = [row['layout_id'] for row in wag]
    if len(names) != 50 or len(set(names)) != 50:
        raise ValueError('the existing WAG file must contain exactly fifty distinct layouts')
    tasksets, _ = scale3000_tasksets()
    by_name = dict(tasksets)
    cases = []
    for index, row in enumerate(wag):
        name = row['layout_id'];taskset = by_name[name]
        detail = json.loads(row['diagnostic'])
        if (detail['scientific_parameters'] != TCP_SCIENTIFIC_CONFIG_V1.scientific_mapping()
                or detail['atomic_tasks'] != len(taskset.tasks)):
            raise ValueError(f'{name}: WAG scientific input differs')
        cases.append((name, taskset, BASE_SEED+index))
    return cases, {row['layout_id']:row for row in wag}


def complete_row(row):
    try:
        initial = int(row['initial_feasible_count'])
        feasible = str(row['final_feasible']).lower()
        first = row['first_feasible_generation']
        return (0 <= initial <= POPULATION_SIZE and feasible in ('true','false')
            and math.isclose(float(row['initial_feasible_rate']),initial/POPULATION_SIZE)
            and math.isfinite(float(row['runtime_s'])) and float(row['runtime_s']) >= 0.
            and int(row['task_count']) > 0 and not row['failure_reason'].startswith('ERROR:')
            and ((feasible=='true' and first!='' and 0<=int(first)<=GENERATIONS
                  and math.isfinite(float(row['best_cmax'])) and float(row['best_cmax'])>0)
                 or (feasible=='false' and first=='' and row['best_cmax']==''
                     and int(row['best_remaining_tasks'])>0 and bool(row['failure_reason']))))
    except (ValueError,TypeError,KeyError,AttributeError):
        return False


def read_rows():
    if not CSV.exists():
        return {}
    with CSV.open(encoding='utf-8', newline='') as stream:
        return {row['layout_id']:row for row in csv.DictReader(stream) if complete_row(row)}


def append_row(row):
    CSV.parent.mkdir(parents=True, exist_ok=True)
    # Every field is single-line. Remove only a torn final write on resumption.
    if CSV.exists():
        with CSV.open('r+b') as stream:
            raw = stream.read()
            if raw and not raw.endswith(b'\n'):
                stream.truncate(raw.rfind(b'\n')+1)
    buffer = io.StringIO(newline='');writer = csv.DictWriter(buffer,FIELDS)
    if not CSV.exists() or not CSV.stat().st_size:
        writer.writeheader()
    writer.writerow(row)
    payload = buffer.getvalue()
    if (CSV.stat().st_size if CSV.exists() else 0)+len(payload.encode('utf-8')) >= LIMIT:
        raise ValueError('approved CSV would exceed 100MB')
    with CSV.open('a',encoding='utf-8',newline='') as stream:
        stream.write(payload);stream.flush()


def run_case(case):
    from numba import set_num_threads
    set_num_threads(1)
    name, taskset, seed = case
    print('ITLFOA_START',name,len(taskset.tasks),'seed',seed,flush=True)
    started = time.perf_counter()
    try:
        result = run_itlfoa_inner(taskset,seed=seed)
        if result.generations != GENERATIONS:
            raise RuntimeError('inner search did not complete eighty generations')
        row = dict(layout_id=name,task_count=len(taskset.tasks),initial_feasible_count=result.initial_feasible_count,
            initial_feasible_rate=result.initial_feasible_count/POPULATION_SIZE,final_feasible=result.final_feasible,
            first_feasible_generation=result.first_feasible_generation,best_cmax=result.best_cmax,
            best_remaining_tasks=result.best_remaining_tasks,runtime_s=result.runtime_s,failure_reason=result.failure_reason)
        print('ITLFOA_RESULT',name,'generations',result.generations,'decodes',result.decoding_calls,
              'replacements',result.replacement_individuals,json.dumps(row,ensure_ascii=False),flush=True)
        return row
    except Exception as error:
        row = dict.fromkeys(FIELDS,'')
        row.update(layout_id=name,task_count=len(taskset.tasks),final_feasible=False,
                   runtime_s=time.perf_counter()-started,failure_reason=f'ERROR: {error!r}')
        print('ITLFOA_ERROR',name,repr(error),flush=True)
        return row


def summarize(cases,wag,rows):
    ordered = [(name,rows[name]) for name,_,_ in cases if name in rows]
    feasible = [(n,row) for n,row in ordered if str(row['final_feasible']).lower()=='true']
    failed = [(n,row) for n,row in ordered if str(row['final_feasible']).lower()!='true']
    initial = sum(int(row['initial_feasible_count'])>0 for _,row in ordered)
    recovered = sum(int(row['initial_feasible_count'])==0 for _,row in feasible)
    initial_individuals = sum(int(row['initial_feasible_count']) for _,row in ordered)
    pairing = dict(both=[],itlfoa_only=[],wag_only=[],neither=[])
    for name,row in ordered:
        a,b = str(row['final_feasible']).lower()=='true',wag[name]['status']=='FEASIBLE'
        pairing['both' if a and b else 'itlfoa_only' if a else 'wag_only' if b else 'neither'].append(name)
    causes = Counter(row['failure_reason'].split(';')[0] for _,row in failed)
    same_rail = 0
    for _,row in failed:
        pieces=row['failure_reason'].split(';')
        if len(pieces)>=3:
            a,b=pieces[2].strip().split('/')
            same_rail+=int(int(a[1:])//2==int(b[1:])//2)
    lines = ['# ITLFOA 内层50排样实测','',
        '原文：[Xiao & Lin (2026), Applied Sciences 16, 1085](https://doi.org/10.3390/app16021085)。核对用户提供PDF第16-20页、第4.2节、Algorithm 1及第5.1节；80代见第5.2节。','',
        '## 实现与必要适配','',
        '- 40个个体、80代、每个个体每代1个邻域；四算子等概率随机选择，无额外扰动概率。每代在父代与40个邻域中做轮盘赌，保留一份全局精英；sigma<0.3时替换8个非精英位置。',
        '- 原文未给轮盘赌权重及sigma归一化公式。本实现按目标排序赋权w=N-首个同分排名（排名从0开始，同分同权），sigma=std((w-min(w))/(max(w)-min(w)))，全同分时为0。这是明确的实现约定，不宣称是作者未公布的公式。',
        '- 可行解仅按Cmax排序。不可行解依次按剩余原子任务数、剩余焊缝长度、部分计划Cmax排序；这是项目TCP死锁适配，非论文原有机制，不给不可行解伪造可行Cmax。',
        '- 基因覆盖固定原子任务，恰好一次、资格合法；解码前复用既有连续原子合并，再复用原方向生成与MOVE/SETUP/WELD/POST模板。方向没有新邻域或新搜索模块。',
        '- 实际WAG50入口使用fixed_taskset.patterns，未走动态_initial_patterns。复用scale3000_tasksets和_blocks_for：基础train.jsonl只含本批train_15，其余49例来自既有scale1000/train.jsonl。全部原几何、固定切分及TCP参数保持相同，没有生成新数据文件。',
        '- 物理配置沿用TCP_SCIENTIFIC_CONFIG_V1：20m×12m、SD=3.5m、DD=3.0m、Y共享带[5,7]；焊接/空走速度0.0108/0.20m/s，SETUP/POST为20/30秒。原论文的工作区及速度没有替换本项目参数，也未人为添加原文的机器人独立X工作区。',
        '- 文献式SSGS仅在完成事件取每台空闲机器人的下一项任务；先筛当前已提交运动冲突，再按剩余焊缝长度剔除冲突候选（长度平局保留较小机器人编号）。不会永久删除被剔除任务，不使用earliest-start派工。',
        '- 一个任务块中的MOVE/SETUP/WELD/POST连续执行。被剔除机器人在当前TCP处WAIT到下一个任务完成事件；连续检查WAIT与活动/候选运动。WAIT不安全时否决对应候选或返回死锁，不回溯、不改变姿态、不另选等待时刻。闭合完成端点后的事件时间取nextafter(T,+inf)，仅分离浮点闭合边界。',
        '- 空路线不占位，最后POST之后释放TCP，沿用既有物理语义。死锁返回已经提交的部分计划；剩余任务数按尚未排入完整任务块的原子任务统计，完整提交的POST才算已安排完成。',
        '- best_remaining_tasks记录所见最优不可行个体的剩余原子任务数，即使另有可行解也保留此诊断；若从未出现不可行个体则为空。',
        '- 所有可行率/Cmax来自本模块的串行解码。没有调用tcp_dispatch_templates、其他调度器或独立认证。WAG为既有操作级派工结果，因此比较的是搜索与各自解码规则的组合，不能将差异单独归因为搜索算子。','',
        '## 运行与样本','',
        '解释器：`D:\\pybullet_test\\.venv\\Scripts\\python.exe`；在DRL目录执行：','',
        '```powershell',
        '$env:MRTA_SCIENCE_VERSION = "tcp_event_v1"',
        '& "D:\\pybullet_test\\.venv\\Scripts\\python.exe" -B -u -X utf8 scripts/archive/run_itlfoa_inner_50.py --workers 3',
        '```','',
        '样本顺序直接采用既有wag_vns_50.csv行顺序，第i条（i从0开始）使用20261129+i。每个进程Numba单线程。逐例保存，仅跳过已完整结束的记录；WAG/HGA没有重跑。参数固定，无参数搜索。每例初始与邻域提案共40+80×40=3240次，另有按既定多样性规则触发的替换解码。','',
        f'已完成 {len(ordered)}/50 例，每例80代；初始种群存在可行个体的排样 {initial}/{len(ordered)}；',
        f'初始个体可行数 {initial_individuals}/{40*len(ordered)}；最终可行 {len(feasible)}/{len(ordered)}；',
        f'初始无可行而最终恢复 {recovered} 例；初始和最终均不可行 {sum(int(row["initial_feasible_count"])==0 for _,row in failed)} 例。','',
        f'初始布局可行率 {initial/max(1,len(ordered)):.1%}；初始个体可行率 {initial_individuals/max(1,40*len(ordered)):.1%}；最终布局可行率 {len(feasible)/max(1,len(ordered)):.1%}。','',
        f'可行子集平均Cmax：{mean(float(row["best_cmax"]) for _,row in feasible):.6f}秒。' if feasible else '本批没有可行解，不报告伪造的Cmax。',
        f'全样本中位运行时间：{median(float(row["runtime_s"]) for _,row in ordered):.6f}秒（首次编译计入对应排样）。' if ordered else '尚无完整结果。','',
        '## 与既有WAG按layout_id对齐','',
        f'两者均可行 {len(pairing["both"])}；仅ITLFOA可行 {len(pairing["itlfoa_only"])}；仅WAG可行 {len(pairing["wag_only"])}；两者均未找到可行解 {len(pairing["neither"])}。','',
        f'同50例WAG已有可行 {sum(row["status"]=="FEASIBLE" for row in wag.values())}/50（使用其原有种子20261129）；ITLFOA采用按序号递增种子，两者也不是等评价次数或相同派工策略的比较。','',
        '## 主要直接阻塞原因','',
        f'- WAIT_CONFLICT_BEFORE_NEXT_COMPLETION：{causes["WAIT_CONFLICT_BEFORE_NEXT_COMPLETION"]}例。已有活动MOVE/WELD等操作在下一个整任务完成事件之前会与空闲机器人的原地WAIT冲突，文献事件推进无法安全延续到该事件。',
        f'- WAIT_VETO_REMOVED_LAST_CANDIDATE：{causes["WAIT_VETO_REMOVED_LAST_CANDIDATE"]}例。候选经过剩余长度仲裁后，幸存任务又被其他机器人的原地WAIT占位否决；此时没有可推进的活动任务。',
        f'- 所选最优失败记录中，同轨机器人对{same_rail}例，对轨机器人对{len(failed)-same_rail}例。',
        f'- 最优失败仍余{min(int(row["best_remaining_tasks"]) for _,row in failed)}–{max(int(row["best_remaining_tasks"]) for _,row in failed)}项原子任务。' if failed else '- 没有最终失败案例。','',
        '## 全部逐例结果','',
        '|序号|layout_id|seed|任务数|初始可行/40|最终可行|首次可行代|可行Cmax(s)|最优不可行剩余|运行(s)|WAG可行|',
        '|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|']
    for index,(name,_,seed) in enumerate(cases):
        if name not in rows:
            continue
        row=rows[name]
        lines.append(f'|{index+1}|{name}|{seed}|{row["task_count"]}|{row["initial_feasible_count"]}|{row["final_feasible"]}|{row["first_feasible_generation"]}|{row["best_cmax"]}|{row["best_remaining_tasks"]}|{float(row["runtime_s"]):.6f}|{wag[name]["status"]=="FEASIBLE"}|')
    lines += ['','## 未获可行解的直接原因','',
              '|layout_id|最优不可行剩余任务|直接原因|','|---|---:|---|']
    for name,row in failed:
        lines.append(f'|{name}|{row["best_remaining_tasks"]}|{row["failure_reason"]}|')
    lines += ['','未找到可行解只说明这一次40个体、80代搜索与任务级SSGS的组合未找到解。初始TCP冲突可由分配/首任务顺序引起；WAIT阻塞直接反映当前候选、原地占位和仅在任务完成事件重试之间的约束交互。仅凭本轮结果不能定量分离搜索覆盖不足与解码规则限制，更不能断言数学无解。',
              '下一步应优先检查已记录的WAIT阻塞和完成事件限制，研究任务级串行规则与TCP操作语义的适配。若需区分搜索与派工，应另行设计保持搜索不变的解码消融，并明确它改变了文献机制；本次不开展交叉重调度、认证或新实验。','']
    text='\n'.join(lines)
    if len(text.encode('utf-8'))>=LIMIT:
        raise ValueError('approved summary would exceed 100MB')
    SUMMARY.write_text(text,encoding='utf-8')
    stats=dict(completed=len(ordered),initial_population_feasible_layouts=initial,final_feasible=len(feasible),
        recovered=recovered,failed=len(failed),pairing={key:len(value) for key,value in pairing.items()})
    print('ITLFOA_SUMMARY',json.dumps(stats,ensure_ascii=False),flush=True)
    return stats


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('workers must be positive')
    cases,wag=load_cases();rows=read_rows()
    pending=[case for case in cases if case[0] not in rows]
    print('ITLFOA_INPUT',json.dumps(dict(target=50,saved=50-len(pending),pending=len(pending),
        workers=min(args.workers,3),population=40,generations=80,neighbors=1,
        selected=[case[0] for case in cases]),ensure_ascii=False),flush=True)
    if args.check_only:
        return
    if min(args.workers,3)==1:
        for case in pending:
            append_row(run_case(case))
    elif pending:
        with ProcessPoolExecutor(max_workers=min(args.workers,3)) as pool:
            futures={pool.submit(run_case,case):case for case in pending}
            for future in as_completed(futures):
                case=futures[future]
                try:
                    row=future.result()
                except Exception as error:
                    row=dict.fromkeys(FIELDS,'')
                    row.update(layout_id=case[0],task_count=len(case[1].tasks),final_feasible=False,
                               runtime_s=0.,failure_reason=f'ERROR: {error!r}')
                append_row(row)
    stats=summarize(cases,wag,read_rows())
    if stats['completed']!=50:
        raise SystemExit('incomplete or ERROR cases remain; completed rows are preserved')


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit('Interrupted; completed CSV rows are preserved for resumption')
