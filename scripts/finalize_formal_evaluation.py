"""Wait for the active frozen grid, then audit and produce its final tables.

Never launches or retries an experiment. The synthetic execution lock is held
through reporting so a cooperating follow-on calibration cannot overlap it.
"""
import argparse
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@contextmanager
def execution_lock(source):
    # Standard-library-only waiting. Do not load Torch/LP backends until ready.
    with (Path(source)/'execution.lock').open('a+b') as handle:
        handle.seek(0);acquired=False
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            acquired=True
            yield
        finally:
            if acquired:
                handle.seek(0)
                if os.name=='nt':msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
                else:fcntl.flock(handle,fcntl.LOCK_UN)


def finalize(source, quality_output, cost_output, *, wait=False):
    source=Path(source);quality_output=Path(quality_output);cost_output=Path(cost_output)
    if quality_output.exists() or cost_output.exists():
        raise FileExistsError('Existing report outputs require inspection; refusing overwrite or partial retry')
    last_progress=None
    while True:
        lock=execution_lock(source)
        try:
            lock.__enter__()
        except OSError:
            if not wait:raise
            try:progress=read(source/'progress.json')
            except (OSError,json.JSONDecodeError):
                time.sleep(15)
                continue
            state=(progress['recorded'],progress['planned'],progress['failures'])
            if state!=last_progress:
                print(f'Waiting for running grid: {state[0]}/{state[1]}, failures={state[2]}',flush=True)
                last_progress=state
            time.sleep(15)
            continue
        try:
            if read(source/'ACTIVE_RUN.json')['status']!='completed':
                raise RuntimeError('Execution lock released without normal completion; inspect original run, no restart')
            from scripts.report_formal_evaluation import generate as quality_report
            from scripts.report_formal_costs import generate as cost_report
            print('Grid released its lock after normal completion. Auditing raw data and generating quality table.',flush=True)
            quality_report(source,quality_output)
            print('Quality table saved. Auditing and generating computation-cost table.',flush=True)
            cost_report(source,cost_output)
            ledger_path=source/'external-interruptions.json'
            if ledger_path.exists():
                ledger=read(ledger_path)
                for event in ledger['events']:
                    archived=(source/event['archived_attempt_directory']).resolve()
                    if not archived.is_relative_to(source.resolve()):raise ValueError('Invalid interrupted-attempt path')
                    for name,sha in event['archived_file_sha256'].items():
                        path=(archived/name).resolve()
                        if not path.is_relative_to(archived) or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
                            raise ValueError('Interrupted-attempt evidence changed')
                    retry=read(source/'runs'/event['job_id']/'result.json')
                    for key in ['phase','task','method','seed','learning_rate','protocol_digest']:
                        if retry[key]!=event['identity'][key]:raise ValueError('Retry identity changed')
                note=('\n## External interruption and authorized retry\n\n'
                      f"{len(ledger['events'])} externally interrupted attempt(s) were preserved and retried with user authorization, "
                      'using unchanged seeds and configurations. No completed result was rerun for better quality. '
                      'Interrupted compute was not saved and remains unknown; reported call totals cover recorded attempts only. '
                      'The retry lineage is in the source grid external-interruptions.json.\n')
                for folder,name in [(quality_output,'summary.json'),(cost_output,'costs.json')]:
                    value=read(folder/name);value['external_interruptions']=ledger
                    (folder/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
                    with (folder/'README.md').open('a',encoding='utf-8') as handle:handle.write(note)
            audit=read(source/'audit-progress.json')
            if not audit['full_grid_complete']:raise RuntimeError('Final audit incomplete')
            lines=['# 最终合成评价完成记录','',
                   f"完整网格：{audit['recorded']}/{audit['planned']}；成功 {audit['completed']}；失败 {audit['failures']}。",
                   f"独立重算目标样本：{audit['objective_rows_recomputed']}。",
                   f"协议身份：`{audit['protocol_digest']}`。",'',
                   f'质量和配对比较表：`{quality_output.resolve()}`。',
                   f'目标/梯度/辅助求解调用量表：`{cost_output.resolve()}`。','',
                   '完整网格包含所有终态；如有失败，对应方法组的主质量统计不可用，不以成功子集替代。',
                   '调用量不是运行速度。统计输出不等于已完成科学解释，也不代表真实应用实验已完成。',
                   '没有重新调参或按效果择优重跑。外部中断的授权补跑记录见 external-interruptions.json（如存在）。',
                   '完整结果的解释与论文使用范围仍需审阅。','']
            completion=source/'COMPLETION.md'
            if completion.exists():raise FileExistsError('Completion record already exists')
            completion.write_text('\n'.join(lines),encoding='utf-8')
            print(f"DONE: {audit['completed']}/{audit['planned']} successful, {audit['failures']} failed; tables ready.",flush=True)
            return audit
        finally:
            lock.__exit__(None,None,None)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'benchmarks/formal-synthetic-evaluation')
    parser.add_argument('--quality-output',type=Path,default=ROOT/'reports/formal-synthetic-summary')
    parser.add_argument('--cost-output',type=Path,default=ROOT/'reports/formal-synthetic-costs')
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args();finalize(args.input,args.quality_output,args.cost_output,wait=args.wait)
